"""Entry point for the regime-trader bot."""

from __future__ import annotations

import argparse
import json
import logging
import signal as _signal
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# ── Constants ──────────────────────────────────────────────────────────────────

_MODEL_PATH         = Path("hmm_model.pkl")
_SNAPSHOT_PATH      = Path("state_snapshot.json")
_MODEL_MAX_AGE_DAYS = 7       # Force retrain if model file is older than this
_BAR_INTERVAL_SECS  = 300     # Heartbeat: poll for new data every 5 minutes
_HISTORY_BARS       = 756     # ~3 years of daily bars for HMM training (252-bar warmup consumes first year)
_EOD_UTC_WINDOW     = (23, 0, 23, 59)   # (h_from, m_from, h_to, m_to) UTC; 7–8 PM ET, inside OPG window (7 PM–9:28 AM ET)


# ── Session state ──────────────────────────────────────────────────────────────

@dataclass
class SessionState:
    start_time:             datetime
    dry_run:                bool           = False
    bars_processed:         int            = 0
    signals_generated:      int            = 0
    orders_submitted:       int            = 0
    orders_filled:          int            = 0
    last_regime:            str            = "UNKNOWN"
    last_daily_run:         Optional[date] = None
    last_weekly_train:      Optional[date] = None
    days_since_first_trade: int            = 0
    recent_signals:         list           = field(default_factory=list)
    errors:                 list           = field(default_factory=list)


# ── Signal handling ────────────────────────────────────────────────────────────

_running = True


def _handle_signal(signum: int, _frame) -> None:
    global _running
    logger.info("Signal %d received — initiating graceful shutdown.", signum)
    _running = False


_signal.signal(_signal.SIGINT,  _handle_signal)
_signal.signal(_signal.SIGTERM, _handle_signal)


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Component wiring ──────────────────────────────────────────────────────────

def build_components(config: dict) -> dict:
    """Instantiate and wire together all system components."""
    from broker.alpaca_client import AlpacaClient
    from broker.order_executor import OrderExecutor
    from broker.position_tracker import PositionTracker
    from core.risk_manager import RiskManager
    from data.feature_engineering import FeatureEngineering
    from data.market_data import MarketData
    from monitoring import Logger, AlertManager
    from monitoring.dashboard import Dashboard, SystemInfo

    # Monitoring setup first so every subsequent log goes to files
    mon_logger = Logger(
        name    = "regime-trader",
        log_dir = Path("logs"),
        level   = "INFO",
    )
    mon_logger.setup()

    alert_mgr = AlertManager(
        rate_limit_minutes = config.get("monitoring", {}).get("alert_rate_limit_minutes", 15),
        logger             = mon_logger,
    )

    from core.trade_memory import TradeMemory

    client  = AlpacaClient()
    account = client.get_account()
    nav     = float(account["portfolio_value"])
    logger.info(
        "Account connected — NAV: $%.2f  Mode: %s",
        nav, "PAPER" if client.paper else "LIVE",
    )
    mon_logger.set_context(equity=nav)

    trade_mem = TradeMemory()
    risk_mgr  = RiskManager(config["risk"], initial_capital=nav)
    tracker   = PositionTracker(client, circuit_breaker=risk_mgr.circuit_breaker)
    executor  = OrderExecutor(client)
    feat_eng = FeatureEngineering()
    mkt_data = MarketData(client, config["broker"])

    dashboard = Dashboard(
        refresh_seconds = config.get("monitoring", {}).get("dashboard_refresh_seconds", 5)
    )

    return {
        "client":       client,
        "executor":     executor,
        "tracker":      tracker,
        "risk_manager": risk_mgr,
        "feat_eng":     feat_eng,
        "market_data":  mkt_data,
        "mon_logger":   mon_logger,
        "alert_mgr":    alert_mgr,
        "dashboard":    dashboard,
        "trade_memory": trade_mem,
    }


# ── HMM lifecycle ─────────────────────────────────────────────────────────────

def _model_needs_retrain() -> bool:
    if not _MODEL_PATH.exists():
        return True
    age = (
        datetime.now(tz=timezone.utc)
        - datetime.fromtimestamp(_MODEL_PATH.stat().st_mtime, tz=timezone.utc)
    ).days
    if age > _MODEL_MAX_AGE_DAYS:
        logger.info("Model is %d days old (max %d) — will retrain.", age, _MODEL_MAX_AGE_DAYS)
        return True
    return False


def _load_engine(config: dict) -> Optional["HMMEngine"]:
    from core.hmm_engine import HMMEngine
    if not _MODEL_PATH.exists():
        return None
    try:
        engine = HMMEngine.load(_MODEL_PATH, config["hmm"])
        return engine
    except Exception as exc:
        logger.warning("Failed to load HMM model: %s — retraining.", exc)
        return None


def _train_engine(
    market_data: "MarketData",
    feat_eng: "FeatureEngineering",
    config: dict,
    symbols: list[str],
    warm_start_model: Optional[object] = None,
) -> "HMMEngine":
    from core.hmm_engine import HMMEngine

    logger.info("Loading %d bars of history for HMM training...", _HISTORY_BARS)
    bars = market_data.load_history(symbols=symbols, n_bars=_HISTORY_BARS)
    if not bars:
        raise RuntimeError("No historical data — check Alpaca credentials.")

    features = feat_eng.build_multi_asset_features(bars)
    if features.empty or len(features) < config["hmm"].get("min_train_bars", 252):
        raise RuntimeError(
            f"Insufficient feature rows for HMM training ({len(features)})."
        )

    engine = HMMEngine(config["hmm"])
    logger.info("Training HMM on %d rows × %d features...", *features.shape)
    engine.fit(features, warm_start_model=warm_start_model)
    engine.save(_MODEL_PATH)
    return engine


# ── Portfolio state ────────────────────────────────────────────────────────────

def _build_portfolio_state(
    account: dict,
    tracker: "PositionTracker",
    risk_manager: "RiskManager",
    flicker_rate: float,
    session: SessionState,
) -> "PortfolioState":
    from core.risk_manager import PortfolioState, PositionRecord, _SECTOR_MAP

    equity = float(account["equity"])
    cash   = float(account["cash"])
    cb     = risk_manager.circuit_breaker

    pos_records: dict[str, PositionRecord] = {}
    with tracker._lock:
        for sym, pos in tracker._positions.items():
            pos_records[sym] = PositionRecord(
                symbol               = sym,
                shares               = max(1, int(pos.qty)),
                avg_cost             = pos.avg_entry_price,
                current_price        = pos.current_price,
                stop_loss            = pos.stop_level,
                sector               = _SECTOR_MAP.get(sym, "UNKNOWN"),
                avg_daily_volume     = 1_000_000.0,
                last_order_time      = pos.entry_time,
                last_order_direction = "LONG",
            )

    return PortfolioState(
        equity                  = equity,
        cash                    = cash,
        buying_power            = float(account["buying_power"]),
        settled_cash            = cash,
        unsettled_cash          = 0.0,
        positions               = pos_records,
        daily_pnl               = equity - cb._daily_open,
        weekly_pnl              = equity - cb._weekly_open,
        peak_equity             = max(equity, cb._peak),
        circuit_breaker_status  = cb.check(),
        flicker_rate            = flicker_rate,
        days_since_first_trade  = session.days_since_first_trade,
        cumulative_pnl          = equity - risk_manager._initial_capital,
        max_historical_drawdown = (cb._history[-1]["peak_dd"] if cb._history else 0.0),
        has_recovered_from_dd   = (
            bool(cb._history) and equity >= cb._peak * 0.995
        ),
    )


# ── Order dispatch ────────────────────────────────────────────────────────────

def _dispatch_signal(
    sig: "Signal",
    executor: "OrderExecutor",
    tracker: "PositionTracker",
    nav: float,
    session: SessionState,
    mon_logger: Optional[object] = None,
    trade_memory: Optional[object] = None,
) -> None:
    from broker.order_executor import OrderStatus

    session.orders_submitted += 1
    if session.dry_run:
        logger.info(
            "[DRY-RUN] Would submit %s %s  size=%.2f%%  stop=%.2f",
            sig.direction, sig.symbol,
            sig.position_size_pct * 100, sig.stop_loss,
        )
        return

    result = executor.submit_order(sig, nav)
    if result.status == OrderStatus.FILLED:
        session.orders_filled += 1
        tracker.apply_fill(
            symbol       = sig.symbol,
            filled_qty   = result.filled_qty,
            filled_price = result.filled_avg_price,
            side         = "buy" if sig.direction == "LONG" else "sell",
            stop_level   = sig.stop_loss,
            entry_regime = sig.regime_name,
        )
        if trade_memory is not None:
            if sig.direction == "LONG":
                trade_memory.record_entry(
                    trade_id    = result.trade_id,
                    symbol      = sig.symbol,
                    regime      = sig.regime_name,
                    entry_price = result.filled_avg_price,
                    size_pct    = sig.position_size_pct,
                )
            else:
                open_id = trade_memory.open_trade_id(sig.symbol)
                if open_id:
                    trade_memory.record_exit(open_id, result.filled_avg_price, "signal")
        if mon_logger is not None:
            mon_logger.log_trade(
                symbol = sig.symbol,
                action = sig.direction,
                qty    = result.filled_qty,
                price  = result.filled_avg_price,
                stop   = sig.stop_loss,
                trade_id = result.trade_id,
            )
        logger.info(
            "FILLED  %s %s  qty=%.0f  avg=$%.4f  [trade=%s]",
            sig.direction, sig.symbol,
            result.filled_qty, result.filled_avg_price, result.trade_id,
        )
    elif result.status.name == "CANCELLED":
        logger.info("Order cancelled (unfilled 30s timeout): %s %s", sig.direction, sig.symbol)
    else:
        logger.warning(
            "Order %s for %s: %s", result.status.name, sig.symbol, result.error or ""
        )


# ── Trailing stop management ──────────────────────────────────────────────────

_REGIME_SEVERITY: dict[str, int] = {
    "CRASH": 0, "STRONG_BEAR": 1, "BEAR": 2, "WEAK_BEAR": 3,
    "NEUTRAL": 4, "WEAK_BULL": 5, "BULL": 6, "STRONG_BULL": 7, "EUPHORIA": 8,
}

# ≥2 severity levels of degradation triggers an exit; mirrors stop-loss logic
_REGIME_EXIT_THRESHOLD: int = 2


def _update_trailing_stops(
    tracker: "PositionTracker",
    executor: "OrderExecutor",
    market_data: "MarketData",
    regime_state: "RegimeState",
    dry_run: bool,
) -> None:
    """Tighten stops when the current regime has deteriorated vs the entry regime."""
    from core.regime_strategies import _compute_atr

    current_sev = _REGIME_SEVERITY.get(regime_state.confirmed_label, 4)

    with tracker._lock:
        positions = list(tracker._positions.items())

    for sym, pos in positions:
        if pos.stop_level <= 0:
            continue
        entry_sev = _REGIME_SEVERITY.get(pos.regime_at_entry, 4)
        if current_sev >= entry_sev:
            continue   # regime is same or better — no tightening

        bars = market_data.get_bars(sym, n_bars=20)
        if bars.empty or len(bars) < 14:
            continue

        atr       = _compute_atr(bars)
        new_stop  = round(pos.current_price - 1.5 * atr, 2)
        if new_stop <= pos.stop_level:
            continue

        if dry_run:
            logger.info(
                "[DRY-RUN] Would tighten stop for %s: %.2f → %.2f", sym, pos.stop_level, new_stop
            )
        else:
            if executor.modify_stop(sym, new_stop):
                tracker.update_stop(sym, new_stop)


# ── Regime-degradation exits ──────────────────────────────────────────────────

def _check_regime_exits(
    tracker: "PositionTracker",
    executor: "OrderExecutor",
    regime_state: "RegimeState",
    dry_run: bool,
    trade_memory: Optional[object] = None,
) -> None:
    """Close positions whose entry regime has degraded ≥2 severity levels.

    Regular longs: close when regime falls ≥2 levels below entry (e.g., entered
    in BULL, now in WEAK_BEAR → 4-level drop → close).
    Inverse ETFs (SH, PSQ): close when regime *improves* ≥2 levels above entry,
    because they lose money in rising markets.
    """
    from core.regime_strategies import INVERSE_ETFS

    current_sev = _REGIME_SEVERITY.get(regime_state.confirmed_label, 4)

    with tracker._lock:
        positions = list(tracker._positions.items())

    for sym, pos in positions:
        if not pos.regime_at_entry:
            continue

        entry_sev = _REGIME_SEVERITY.get(pos.regime_at_entry, 4)

        if sym in INVERSE_ETFS:
            # Inverse ETF: regime improving means the "bear" thesis is done
            improvement = current_sev - entry_sev
            if improvement < _REGIME_EXIT_THRESHOLD:
                continue
            reason = (
                f"inverse-ETF exit: regime improved {improvement} level(s) "
                f"from {pos.regime_at_entry} (sev={entry_sev}) "
                f"to {regime_state.confirmed_label} (sev={current_sev})"
            )
        else:
            # Regular long: regime deteriorating means the bull thesis is done
            degradation = entry_sev - current_sev
            if degradation < _REGIME_EXIT_THRESHOLD:
                continue
            reason = (
                f"regime exit: degraded {degradation} level(s) "
                f"from {pos.regime_at_entry} (sev={entry_sev}) "
                f"to {regime_state.confirmed_label} (sev={current_sev})"
            )

        logger.info("CLOSING %s — %s", sym, reason)
        if dry_run:
            logger.info("[DRY-RUN] Would close %s: %s", sym, reason)
        else:
            try:
                exit_price = pos.current_price or pos.avg_entry_price
                result = executor.close_position(sym)
                logger.info("Closed %s: %s", sym, result)
                if trade_memory is not None:
                    open_id = trade_memory.open_trade_id(sym)
                    if open_id:
                        trade_memory.record_exit(open_id, exit_price, "regime_exit")
            except Exception as exc:
                logger.error("Failed to close %s: %s", sym, exc)


# ── State snapshot ────────────────────────────────────────────────────────────

def _save_snapshot(
    session: SessionState,
    tracker: "PositionTracker",
    regime_state: Optional["RegimeState"],
) -> None:
    with tracker._lock:
        positions_data = {
            sym: {
                "qty":            pos.qty,
                "avg_entry_price":pos.avg_entry_price,
                "stop_level":     pos.stop_level,
                "entry_time":     pos.entry_time.isoformat() if pos.entry_time else None,
                "regime_at_entry":pos.regime_at_entry,
            }
            for sym, pos in tracker._positions.items()
        }

    payload = {
        "session_start":           session.start_time.isoformat(),
        "snapshot_time":           datetime.now(tz=timezone.utc).isoformat(),
        "days_since_first_trade":  session.days_since_first_trade,
        "bars_processed":          session.bars_processed,
        "signals_generated":       session.signals_generated,
        "orders_filled":           session.orders_filled,
        "last_regime":             session.last_regime,
        "last_daily_run":          session.last_daily_run.isoformat() if session.last_daily_run else None,
        "last_weekly_train":       session.last_weekly_train.isoformat() if session.last_weekly_train else None,
        "nav":                     tracker.get_nav(),
        "regime": {
            "label":       regime_state.confirmed_label,
            "probability": regime_state.probability,
            "state_id":    regime_state.state_id,
        } if regime_state else None,
        "positions": positions_data,
    }
    _SNAPSHOT_PATH.write_text(json.dumps(payload, indent=2))
    logger.info("State snapshot saved → %s", _SNAPSHOT_PATH)


def _load_snapshot() -> Optional[dict]:
    if not _SNAPSHOT_PATH.exists():
        return None
    try:
        return json.loads(_SNAPSHOT_PATH.read_text())
    except Exception as exc:
        logger.warning("Could not load snapshot: %s", exc)
        return None


def _restore_session(snapshot: dict, session: SessionState) -> None:
    """Restore session counters and date tracking from a previous snapshot."""
    if snap_start := snapshot.get("session_start"):
        try:
            prev_start = datetime.fromisoformat(snap_start)
            session.days_since_first_trade = snapshot.get("days_since_first_trade", 0)
            session.bars_processed  = snapshot.get("bars_processed", 0)
            session.orders_filled   = snapshot.get("orders_filled", 0)
            session.last_regime     = snapshot.get("last_regime", "UNKNOWN")
            if ldr := snapshot.get("last_daily_run"):
                session.last_daily_run = date.fromisoformat(ldr)
            if lwt := snapshot.get("last_weekly_train"):
                session.last_weekly_train = date.fromisoformat(lwt)
            logger.info(
                "Session restored from snapshot (prev start: %s, bars: %d).",
                prev_start.date(), session.bars_processed,
            )
        except Exception as exc:
            logger.warning("Snapshot restore partial — some fields reset: %s", exc)


# ── Bar cycle ─────────────────────────────────────────────────────────────────

def run_bar_cycle(
    components: dict,
    config: dict,
    session: SessionState,
    engine: "HMMEngine",
    orchestrator: "StrategyOrchestrator",
    regime_state_ref: list,    # mutable single-element list used as an out-param
) -> None:
    """Execute one full pipeline cycle: data → features → regime → signals → orders."""
    client       = components["client"]
    executor     = components["executor"]
    tracker      = components["tracker"]
    risk_manager = components["risk_manager"]
    feat_eng     = components["feat_eng"]
    market_data  = components["market_data"]
    trade_memory = components.get("trade_memory")
    symbols      = config["broker"]["symbols"]

    # 1. Fetch latest bar for each symbol
    try:
        bars = market_data.update(symbols)
        if not bars:
            logger.warning("Data feed returned empty — skipping cycle.")
            return
    except Exception as exc:
        logger.error("Data feed error: %s — pausing signals, keeping stops.", exc)
        session.errors = (session.errors + [str(exc)])[-10:]
        return

    # 2. Compute features on the rolling cache window
    try:
        bar_windows = {
            sym: market_data.get_bars(sym) for sym in symbols
            if sym in bars and not market_data.get_bars(sym).empty
        }
        if not bar_windows:
            logger.warning("No cached bar data — skipping feature computation.")
            return
        features = feat_eng.build_multi_asset_features(bar_windows)
        if features.empty:
            logger.warning("Feature matrix is empty — skipping cycle.")
            return
    except Exception as exc:
        logger.error("Feature engineering failed: %s — skipping cycle.", exc)
        return

    # 3. Filtered HMM prediction (forward algorithm, no look-ahead)
    try:
        new_regime = engine.predict_current(features.tail(1))
        regime_state_ref[0] = new_regime
    except Exception as exc:
        logger.error("HMM prediction failed: %s — holding last regime.", exc)
        if regime_state_ref[0] is None:
            return   # cannot proceed without any regime
        new_regime = regime_state_ref[0]

    # 4–5. Regime stability + flicker checks (encoded in RegimeState flags)
    is_flickering = engine.is_flickering()
    flicker_rate  = engine.get_regime_flicker_rate()
    alert_mgr     = components.get("alert_mgr")
    mon_logger    = components.get("mon_logger")

    # 4b. Cross-check HMM against simple MA200+VIX detector.
    # When the two models disagree by ≥2 severity tiers, treat as uncertain.
    try:
        from core.simple_regime import SimpleRegimeDetector
        spy_bars = market_data.get_bars("SPY")
        if not spy_bars.empty and len(spy_bars) >= 200:
            _simple_det = SimpleRegimeDetector()
            agrees, _sr = _simple_det.agrees_with_hmm(
                new_regime.confirmed_label, spy_bars, vix_level=None
            )
            if not agrees and not is_flickering:
                logger.info(
                    "SimpleRegime disagrees with HMM (%s vs %s) — activating uncertainty mode.",
                    _sr.label, new_regime.confirmed_label,
                )
                is_flickering = True   # halves all position sizes via orchestrator
    except Exception as _exc:
        logger.debug("SimpleRegime check skipped: %s", _exc)

    if engine.detect_regime_change():
        logger.info(
            "Regime change: %s → %s  (p=%.2f  stable=%s)",
            session.last_regime, new_regime.confirmed_label,
            new_regime.probability, new_regime.is_confirmed,
        )
        if alert_mgr:
            alert_mgr.regime_change(
                session.last_regime,
                new_regime.confirmed_label,
                new_regime.probability,
            )
        if mon_logger:
            mon_logger.log_regime(
                new_regime.confirmed_label,
                new_regime.probability,
                engine._n_states,
                new_regime.is_confirmed,
            )

    flicker_threshold = config.get("hmm", {}).get("flicker_threshold", 4)
    if is_flickering and alert_mgr:
        alert_mgr.flicker_exceeded(flicker_rate, flicker_threshold)

    session.last_regime    = new_regime.confirmed_label
    session.bars_processed += 1

    # Suppress signals during unstable transition unless already confirmed
    if new_regime.in_transition and not new_regime.is_confirmed:
        logger.debug(
            "Regime transitioning (%s p=%.2f consecutive=%d) — suppressing signals.",
            new_regime.label, new_regime.probability, new_regime.consecutive_bars,
        )
        _update_trailing_stops(tracker, executor, market_data, new_regime, session.dry_run)
        return

    # 6. StrategyOrchestrator: target allocation per symbol
    try:
        signals = orchestrator.generate_signals(
            symbols=symbols,
            bars={sym: market_data.get_bars(sym) for sym in symbols},
            regime_state=new_regime,
            is_flickering=is_flickering,
        )
    except Exception as exc:
        logger.error("Signal generation failed: %s", exc)
        signals = []

    # 7. Risk validation and order dispatch
    account = client.get_account()
    nav     = float(account["portfolio_value"])
    ps      = _build_portfolio_state(account, tracker, risk_manager, flicker_rate, session)

    for sig in signals:
        session.signals_generated += 1
        try:
            decision = risk_manager.validate_signal(sig, ps)
        except Exception as exc:
            logger.error("Risk validation raised for %s: %s", sig.symbol, exc)
            continue

        entry = {
            "time":   sig.timestamp.isoformat(),
            "symbol": sig.symbol,
            "action": sig.direction,
            "size":   sig.position_size_pct,
            "regime": sig.regime_name,
            "approved": decision.approved,
        }

        if decision.approved and decision.modified_signal:
            msig = decision.modified_signal
            if decision.modifications:
                logger.info(
                    "Risk modifications — %s: %s",
                    msig.symbol, " | ".join(decision.modifications),
                )
            _dispatch_signal(msig, executor, tracker, nav, session, mon_logger, trade_memory)
            entry["modifications"] = decision.modifications
        else:
            logger.info(
                "Signal rejected — %s: %s", sig.symbol, decision.rejection_reason
            )
            entry["rejection"] = decision.rejection_reason

        session.recent_signals = (session.recent_signals + [entry])[-20:]

    # 8. Reconcile any stop-loss exits the live loop missed (broker-side fills)
    if trade_memory is not None:
        open_syms = set(tracker._positions.keys())
        price_map = {s: float(market_data.get_bars(s)["close"].iloc[-1])
                     for s in symbols if not market_data.get_bars(s).empty}
        trade_memory.reconcile_exits(open_syms, price_map)

    # Regime-degradation exits (close positions whose entry thesis is invalidated)
    _check_regime_exits(tracker, executor, new_regime, session.dry_run, trade_memory)

    # Update trailing stops (tighten but don't exit, for positions that remain)
    _update_trailing_stops(tracker, executor, market_data, new_regime, session.dry_run)

    # 9. Circuit breaker check + NAV update
    cb_status = risk_manager.update_equity(nav, new_regime.confirmed_label)
    if cb_status.is_halt():
        logger.warning("CIRCUIT BREAKER HALT: %s — no new orders this cycle.", cb_status.value)
        if alert_mgr:
            alert_mgr.circuit_breaker(
                cb_status.value,
                f"Equity=${nav:,.2f}  Regime={new_regime.confirmed_label}",
            )
    elif cb_status.is_reduce() and alert_mgr:
        alert_mgr.circuit_breaker(
            cb_status.value,
            f"Position sizes halved. Equity=${nav:,.2f}",
        )

    # Update monitoring context for subsequent log entries
    if mon_logger:
        pos_syms = list(tracker._positions.keys())
        mon_logger.set_context(
            regime      = new_regime.confirmed_label,
            probability = new_regime.probability,
            equity      = nav,
            daily_pnl   = nav - risk_manager.circuit_breaker._daily_open,
            positions   = pos_syms,
        )

    # 10. Broadcast new regime to position tracker
    tracker.update_regime(new_regime.confirmed_label)

    logger.info(
        "Bar complete — regime=%s (p=%.2f  confirmed=%s  flickering=%s)  "
        "signals=%d  orders_submitted=%d  CB=%s",
        new_regime.confirmed_label, new_regime.probability,
        new_regime.is_confirmed, is_flickering,
        len(signals), session.orders_submitted, cb_status.value,
    )


# ── Timing helpers ────────────────────────────────────────────────────────────

def _in_eod_window(now: datetime) -> bool:
    """True during the post-close processing window (covers EDT and EST close)."""
    h, m = now.hour, now.minute
    h_from, m_from, h_to, m_to = _EOD_UTC_WINDOW
    start = h_from * 60 + m_from
    end   = h_to   * 60 + m_to
    return start <= h * 60 + m <= end


def _is_monday(now: datetime) -> bool:
    return now.weekday() == 0   # Monday = 0


# ── Shutdown ──────────────────────────────────────────────────────────────────

def _shutdown(
    components: dict,
    session: SessionState,
    regime_state: Optional["RegimeState"],
) -> None:
    """Graceful shutdown: close feeds, save state, print summary."""
    logger.info("Shutting down...")

    tracker      = components["tracker"]
    market_data  = components["market_data"]

    if dashboard := components.get("dashboard"):
        dashboard.stop()

    market_data.stop_streaming()
    tracker.stop_streaming()

    # Do NOT close positions — stops are in place
    logger.info("Positions left open with active stops (no forced liquidation).")

    _save_snapshot(session, tracker, regime_state)

    elapsed = datetime.now(tz=timezone.utc) - session.start_time
    print(
        f"\n{'─' * 60}\n"
        f"  SESSION SUMMARY\n"
        f"{'─' * 60}\n"
        f"  Duration:         {str(elapsed).split('.')[0]}\n"
        f"  Bars processed:   {session.bars_processed}\n"
        f"  Signals:          {session.signals_generated}\n"
        f"  Orders submitted: {session.orders_submitted}\n"
        f"  Orders filled:    {session.orders_filled}\n"
        f"  Last regime:      {session.last_regime}\n"
        f"  Mode:             {'DRY-RUN' if session.dry_run else 'LIVE'}\n"
        f"{'─' * 60}\n"
    )


# ── Startup sequence ──────────────────────────────────────────────────────────

def startup(
    config: dict,
    dry_run: bool = False,
) -> tuple[dict, "HMMEngine", "StrategyOrchestrator", SessionState]:
    """Full startup sequence; returns wired components ready for the main loop."""
    from core.regime_strategies import StrategyOrchestrator

    session = SessionState(start_time=datetime.now(tz=timezone.utc), dry_run=dry_run)

    # 1. Connect broker and build components
    components = build_components(config)
    client     = components["client"]
    market_data = components["market_data"]
    feat_eng   = components["feat_eng"]
    tracker    = components["tracker"]
    symbols    = config["broker"]["symbols"]

    # 2. Check market hours
    clock = client.get_clock()
    if clock["is_open"]:
        logger.info("Market is OPEN — starting live.")
    else:
        logger.info(
            "Market is closed. Next open: %s. Proceeding with startup.",
            clock["next_open"],
        )

    # 3. Load or train HMM
    engine: Optional["HMMEngine"] = None
    if not _model_needs_retrain():
        engine = _load_engine(config)

    if engine is None:
        logger.info("Training HMM model...")
        engine = _train_engine(market_data, feat_eng, config, symbols)
        session.last_weekly_train = datetime.now(tz=timezone.utc).date()
    else:
        # Load history for feature cache even if model is fresh
        logger.info("Loading history into market data cache...")
        market_data.load_history(symbols=symbols, n_bars=_HISTORY_BARS)

    # Prime forward-algorithm cache on full history so predict_current() works
    logger.info("Priming HMM alpha cache...")
    full_bars     = {sym: market_data.get_bars(sym) for sym in symbols if not market_data.get_bars(sym).empty}
    full_features = feat_eng.build_multi_asset_features(full_bars)
    if not full_features.empty:
        engine.predict_regime_filtered(full_features)

    # 4. Initialize risk manager (NAV already set in build_components)
    risk_manager = components["risk_manager"]
    equity       = float(client.get_account()["equity"])
    risk_manager.reset_daily(equity)
    if _is_monday(datetime.now(tz=timezone.utc)):
        risk_manager.reset_weekly(equity)

    # 5. Sync positions and reconcile
    logger.info("Syncing positions with Alpaca...")
    tracker.sync()

    # 6. Check for snapshot recovery
    snapshot = _load_snapshot()
    if snapshot:
        _restore_session(snapshot, session)
        logger.info("Recovered from previous session snapshot.")
    else:
        logger.info("No previous snapshot found — fresh session.")

    # 7. Start WebSocket data feeds
    tracker.start_streaming()
    # Note: market_data bar subscription is optional for daily-bar mode;
    # we poll via update() on each heartbeat instead.

    # 8. Build orchestrator (with trade memory for adaptive sizing)
    orchestrator = StrategyOrchestrator(
        config["strategy"], engine._regime_infos,
        trade_memory=components.get("trade_memory"),
    )

    # 9. Start terminal dashboard (non-blocking)
    dashboard = components.get("dashboard")
    if dashboard:
        dashboard.start()

    # Print system state
    _print_system_state(client, tracker, engine, session)
    logger.info("System online.")

    return components, engine, orchestrator, session


def _print_system_state(
    client: "AlpacaClient",
    tracker: "PositionTracker",
    engine: "HMMEngine",
    session: SessionState,
) -> None:
    acct      = client.get_account()
    snap      = tracker.sync()
    mode      = "PAPER" if client.paper else "LIVE ⚠️"
    dry_label = "  [DRY-RUN]" if session.dry_run else ""

    print(
        f"\n{'═' * 60}\n"
        f"  REGIME TRADER — {mode}{dry_label}\n"
        f"{'═' * 60}\n"
        f"  NAV:          ${float(acct['portfolio_value']):>12,.2f}\n"
        f"  Cash:         ${float(acct['cash']):>12,.2f}\n"
        f"  Buying power: ${float(acct['buying_power']):>12,.2f}\n"
        f"  Open positions: {len(snap.positions)}\n"
        f"  HMM states:     {engine._n_states}\n"
        f"  HMM BIC:        {engine._selected_bic:.2f}\n"
        f"  Model trained:  {engine._training_date}\n"
        f"{'═' * 60}\n"
    )


# ── Live trading loop ─────────────────────────────────────────────────────────

def run_live(config: dict, dry_run: bool = False) -> None:
    """Main loop: poll every 5 minutes, run daily bar at EOD, weekly retrain."""
    components, engine, orchestrator, session = startup(config, dry_run=dry_run)
    market_data  = components["market_data"]
    tracker      = components["tracker"]
    risk_manager = components["risk_manager"]
    client       = components["client"]
    feat_eng     = components["feat_eng"]
    symbols      = config["broker"]["symbols"]

    regime_state_ref: list = [None]   # mutable container for current RegimeState

    try:
        while _running:
            loop_start = datetime.now(tz=timezone.utc)

            try:
                now = loop_start
                today = now.date()

                # ── Weekly retrain on Monday before market open ────────────────
                if (
                    _is_monday(now)
                    and now.hour < 13                      # before 9 AM ET open
                    and session.last_weekly_train != today
                ):
                    logger.info("Weekly HMM retrain starting (warm-start from prior model)...")
                    prev_hmm_model = engine._model   # preserve prior params for warm-start
                    engine = _train_engine(market_data, feat_eng, config, symbols,
                                          warm_start_model=prev_hmm_model)
                    session.last_weekly_train = today
                    # Re-prime alpha cache
                    full_bars = {sym: market_data.get_bars(sym) for sym in symbols if not market_data.get_bars(sym).empty}
                    full_feats = feat_eng.build_multi_asset_features(full_bars)
                    if not full_feats.empty:
                        engine.predict_regime_filtered(full_feats)
                    orchestrator._trade_memory = components.get("trade_memory")
                    orchestrator.update_regime_infos(engine._regime_infos)
                    logger.info("Weekly retrain complete.")
                    if am := components.get("alert_mgr"):
                        am.hmm_retrained(engine._n_states, engine._selected_bic)

                # ── Daily reset at market open ─────────────────────────────────
                if client.is_market_open():
                    clock_info = client.get_clock()
                    if session.last_daily_run != today:
                        equity = float(client.get_account()["equity"])
                        risk_manager.reset_daily(equity)
                        if _is_monday(now):
                            risk_manager.reset_weekly(equity)
                        session.days_since_first_trade += 1

                # ── End-of-day bar cycle ───────────────────────────────────────
                if _in_eod_window(now) and session.last_daily_run != today:
                    logger.info("EOD bar cycle for %s", today)
                    run_bar_cycle(
                        components, config, session,
                        engine, orchestrator, regime_state_ref,
                    )
                    session.last_daily_run = today
                    _save_snapshot(session, tracker, regime_state_ref[0])

                # ── Mid-day: refresh prices + trail stops ─────────────────────
                elif client.is_market_open():
                    try:
                        market_data.update(symbols)
                        # Refresh position prices from latest bars
                        with tracker._lock:
                            for sym in list(tracker._positions.keys()):
                                bar = market_data.get_latest_bar(sym)
                                if bar is not None and not bar.empty:
                                    tracker._positions[sym].current_price = float(bar["close"])
                    except Exception as exc:
                        logger.warning("Mid-day price refresh failed: %s", exc)

                    if regime_state_ref[0] is not None:
                        from broker.order_executor import OrderExecutor
                        _update_trailing_stops(
                            tracker, components["executor"],
                            market_data, regime_state_ref[0],
                            session.dry_run,
                        )

                    # Circuit breaker update
                    try:
                        equity = float(client.get_account()["equity"])
                        risk_manager.update_equity(
                            equity,
                            regime_state_ref[0].confirmed_label if regime_state_ref[0] else "UNKNOWN",
                        )
                    except Exception as exc:
                        logger.warning("Equity update failed: %s", exc)

            except Exception as exc:
                tb = traceback.format_exc()
                logger.error("Unhandled error in main loop:\n%s", tb)
                session.errors = (session.errors + [str(exc)])[-10:]
                _save_snapshot(session, tracker, regime_state_ref[0])

            # Sleep for the remainder of the 5-minute interval
            elapsed = (datetime.now(tz=timezone.utc) - loop_start).total_seconds()
            time.sleep(max(0.0, _BAR_INTERVAL_SECS - elapsed))

    finally:
        _shutdown(components, session, regime_state_ref[0])


# ── Backtest helpers ──────────────────────────────────────────────────────────

def _load_bars(
    symbols: list[str],
    start: str,
    end: str,
    config: dict,
) -> "dict[str, pd.DataFrame]":
    import pandas as pd

    bars: dict = {}
    for sym in symbols:
        local = Path(f"data/{sym}.csv")
        if local.exists():
            df = pd.read_csv(local, index_col=0, parse_dates=True)
            df.columns = [c.lower() for c in df.columns]
            df = df.loc[start:end].sort_index()
            if len(df) > 0:
                bars[sym] = df
                logger.info("Loaded %d bars for %s from %s", len(df), sym, local)
            else:
                logger.warning("No bars in range [%s, %s] for %s", start, end, sym)
        else:
            logger.warning("No local CSV at %s. Trying Alpaca...", local)
            try:
                from broker.alpaca_client import AlpacaClient
                from data.market_data import MarketData
                client   = AlpacaClient()
                mkt      = MarketData(client, config["broker"])
                df       = mkt.get_historical_bars(sym, "1Day", start=start, end=end)
                if len(df) > 0:
                    bars[sym] = df
            except Exception as exc:
                logger.error("Could not load bars for %s: %s", sym, exc)
    return bars


def _run_backtest(args: argparse.Namespace, config: dict) -> None:
    from backtest.backtester import Backtester, BacktestConfig
    from backtest.performance import PerformanceAnalyzer, print_report, to_csv

    bt_cfg = config.get("backtest", {})
    backtest_config = BacktestConfig(
        initial_capital = bt_cfg.get("initial_capital", 100_000),
        train_window    = bt_cfg.get("train_window",     252),
        oos_window      = bt_cfg.get("step_size",        126),
        step_size       = bt_cfg.get("step_size",        126),
        slippage_pct    = bt_cfg.get("slippage_pct",     0.0005),
        risk_free_rate  = bt_cfg.get("risk_free_rate",   0.045),
    )

    symbols = args.symbols if args.symbols else config["broker"]["symbols"][:1]
    logger.info("Loading bars for %s from %s to %s...", symbols, args.start, args.end)
    bars = _load_bars(symbols, args.start, args.end, config)
    if not bars:
        print("ERROR: No bar data. Provide local CSVs under data/<SYMBOL>.csv.", file=sys.stderr)
        sys.exit(1)

    backtester = Backtester(
        config          = backtest_config,
        hmm_config      = config["hmm"],
        strategy_config = config["strategy"],
        risk_config     = config["risk"],
    )
    logger.info("Running walk-forward backtest...")
    result = backtester.run(bars, symbols=symbols)

    analyzer = PerformanceAnalyzer(risk_free_rate=backtest_config.risk_free_rate)
    if len(result.equity_curve) > 1:
        metrics = analyzer.compute(
            result.equity_curve, result.trades,
            result.regime_labels, regime_confidence=result.regime_confidence,
        )
        result.metrics = vars(metrics)
        print_report(metrics, result.benchmarks)
        to_csv(result, output_dir="backtest_output")

    if getattr(args, "stress_test", False):
        from backtest.stress_test import StressTest, print_stress_summary, print_monte_carlo_summary
        logger.info("Running stress tests...")
        stress = StressTest(bars)
        bt_fn  = lambda b: backtester.run(b, symbols=symbols)
        sr     = stress.run_all(bt_fn)
        print_stress_summary(sr)
        mc     = stress.run_monte_carlo_crashes(bt_fn, n_sims=100)
        print_monte_carlo_summary(mc)


def _run_train_only(config: dict) -> None:
    """Train HMM, save model, and exit."""
    from dotenv import load_dotenv
    load_dotenv()

    components  = build_components(config)
    market_data = components["market_data"]
    feat_eng    = components["feat_eng"]
    symbols     = config["broker"]["symbols"]

    logger.info("Train-only mode — training and saving model.")
    engine = _train_engine(market_data, feat_eng, config, symbols)
    print(
        f"\nHMM training complete:\n"
        f"  n_states:  {engine._n_states}\n"
        f"  BIC:       {engine._selected_bic:.2f}\n"
        f"  Converged: {engine._model.monitor_.converged}\n"
        f"  Saved to:  {_MODEL_PATH}\n"
    )


def _run_dashboard(config: dict) -> None:
    """Display a snapshot of the last saved session state and exit."""
    from rich.console import Console
    from rich.table import Table

    snapshot = _load_snapshot()
    if snapshot is None:
        print("No state_snapshot.json found. Start the live bot first.")
        return

    console = Console()
    t = Table(title="Regime Trader — Last Snapshot", show_header=True)
    t.add_column("Field", style="cyan")
    t.add_column("Value", style="white")

    t.add_row("Snapshot time",    snapshot.get("snapshot_time", "—"))
    t.add_row("Session start",    snapshot.get("session_start", "—"))
    t.add_row("NAV",              f"${float(snapshot.get('nav', 0)):,.2f}")
    t.add_row("Bars processed",   str(snapshot.get("bars_processed", 0)))
    t.add_row("Orders filled",    str(snapshot.get("orders_filled", 0)))
    t.add_row("Last regime",      snapshot.get("last_regime", "—"))

    if r := snapshot.get("regime"):
        t.add_row("Regime label",   r["label"])
        t.add_row("Regime p",       f"{r['probability']:.2%}")

    console.print(t)

    positions = snapshot.get("positions", {})
    if positions:
        pt = Table(title="Open Positions")
        pt.add_column("Symbol");  pt.add_column("Qty")
        pt.add_column("Avg Entry");  pt.add_column("Stop")
        pt.add_column("Regime @ Entry")
        for sym, p in positions.items():
            pt.add_row(
                sym, str(p["qty"]),
                f"${p['avg_entry_price']:.2f}", f"${p['stop_level']:.2f}",
                p["regime_at_entry"],
            )
        console.print(pt)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="regime-trader — HMM-driven systematic equity trading bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Live-mode flags
    p.add_argument("--dry-run",     action="store_true", help="Full pipeline with no real orders")
    p.add_argument("--train-only",  action="store_true", help="Train HMM and exit")
    p.add_argument("--dashboard",   action="store_true", help="Show snapshot dashboard and exit")

    # Sub-commands
    sub = p.add_subparsers(dest="command")

    bt = sub.add_parser("backtest", help="Walk-forward backtest")
    bt.add_argument("--symbols",     nargs="+", default=None)
    bt.add_argument("--start",       default="2018-01-01")
    bt.add_argument("--end",         default="2024-12-31")
    bt.add_argument("--compare",     action="store_true", help="Show benchmark comparisons")
    bt.add_argument("--stress-test", action="store_true", help="Run stress tests after backtest")

    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    args   = _parse_args()
    config = load_config()

    # Sub-commands
    if args.command == "backtest":
        _run_backtest(args, config)
        return

    # Flags that don't need a broker connection
    if args.dashboard:
        _run_dashboard(config)
        return

    # Flags that need broker / credentials
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if args.train_only:
        _run_train_only(config)
        return

    # Default: live (or dry-run) trading loop
    run_live(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
