"""Walk-forward allocation backtester."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from core.hmm_engine import HMMEngine
from core.regime_strategies import StrategyOrchestrator, RegimeStrategies
from core.risk_manager import RiskManager
from core.signal_generator import SignalGenerator
from data.feature_engineering import FeatureEngineering

logger = logging.getLogger(__name__)


# ── Config ─────────────────────────────────────────────────────────────────────

@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    train_window: int = 252         # IS bars (≈1 year)
    oos_window: int = 126           # OOS bars per step (≈6 months)
    step_size: int = 126            # Walk-forward step in bars
    slippage_pct: float = 0.0005   # Per-side slippage fraction (0.05%)
    risk_free_rate: float = 0.045
    rebalance_threshold: float = 0.10   # Minimum allocation change to trigger rebalance
    fill_delay_bars: int = 1            # Signal at bar N → fill at bar N+1 open


# ── Data containers ────────────────────────────────────────────────────────────

@dataclass
class TradeRecord:
    date: pd.Timestamp
    symbol: str
    action: str          # "BUY" | "SELL"
    qty: int             # shares traded (positive=bought, negative=sold)
    fill_price: float
    slippage_cost: float
    alloc_before: float  # fraction of NAV before fill
    alloc_after: float   # fraction of NAV after fill
    realized_pnl: float  # non-zero only on sells (FIFO cost basis)
    regime_label: str
    confidence: float
    window_idx: int


@dataclass
class WindowResult:
    window_idx: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp
    n_states: int
    equity_slice: pd.Series
    trades: list
    regime_slice: pd.Series
    confidence_slice: pd.Series


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    regime_labels: pd.Series
    regime_confidence: pd.Series
    windows: list
    metrics: dict = field(default_factory=dict)
    config: Optional[BacktestConfig] = None
    benchmarks: dict = field(default_factory=dict)


# ── Engine ─────────────────────────────────────────────────────────────────────

class Backtester:
    """Walk-forward backtester that re-trains the HMM at each step.

    Capital is persistent across windows; positions carry over so the equity
    curve is continuous.  Signals are generated at bar N's close and executed
    at bar N+1's open (fill_delay_bars=1).

    Allocation math
    ---------------
    At each rebalance::

        target_shares = int(NAV * target_weight / fill_price)
        delta         = target_shares - current_shares
        cash         -= delta * fill_price + slippage

    When leverage > 1.0 the target_weight > 1.0, target_shares * price > NAV,
    and cash goes negative (margin).  equity = cash + shares * price is still
    correct because the share value exceeds the margin debt.
    """

    def __init__(
        self,
        config: BacktestConfig,
        hmm_config: dict,
        strategy_config: dict,
        risk_config: dict,
    ) -> None:
        self.config = config
        self.hmm_config = hmm_config
        self.strategy_config = strategy_config
        self.risk_config = risk_config
        self.feature_eng = FeatureEngineering()

    # ── Public ─────────────────────────────────────────────────────────────────

    def run(
        self,
        bars: dict[str, pd.DataFrame],
        symbols: Optional[list[str]] = None,
    ) -> BacktestResult:
        """Execute the full walk-forward backtest.

        Args:
            bars: symbol → OHLCV DataFrame (must include 'close'; 'open' used for fills).
            symbols: Subset to trade; defaults to all keys in bars.

        Returns:
            BacktestResult with concatenated OOS equity, trade log, regime history.
        """
        if symbols is None:
            symbols = list(bars.keys())

        bars = self._align_bars(bars, symbols)
        primary = symbols[0]

        # Build features causally on the full dataset.
        # Rolling z-scores use only past data, so this has no look-ahead bias.
        all_features = self._build_features(bars, symbols)
        n_feat = len(all_features)

        min_required = self.config.train_window + self.config.oos_window
        if n_feat < min_required:
            raise ValueError(
                f"Need ≥{min_required} feature rows after NaN drop; got {n_feat}. "
                f"Provide more history or reduce train_window."
            )

        # Persistent portfolio state across windows
        cash: float = self.config.initial_capital
        positions: dict[str, int] = {s: 0 for s in symbols}
        cost_basis: dict[str, float] = {s: 0.0 for s in symbols}

        windows: list[WindowResult] = []
        all_equity: list[pd.Series] = []
        all_regimes: list[pd.Series] = []
        all_confidence: list[pd.Series] = []
        all_trades: list[TradeRecord] = []

        is_len = self.config.train_window
        oos_len = self.config.oos_window
        step = self.config.step_size
        feat_start = 0
        window_idx = 0

        while feat_start + is_len + oos_len <= n_feat:
            is_feats = all_features.iloc[feat_start : feat_start + is_len]
            oos_feats = all_features.iloc[feat_start + is_len : feat_start + is_len + oos_len]

            is_end_date = is_feats.index[-1]
            oos_start_date = oos_feats.index[0]
            oos_end_date = oos_feats.index[-1]

            logger.info(
                "Window %d: IS %s→%s  OOS %s→%s  (%d IS feat rows)",
                window_idx,
                is_feats.index[0].date(), is_end_date.date(),
                oos_start_date.date(), oos_end_date.date(),
                len(is_feats),
            )

            # Slice raw bars for this OOS window
            oos_bars_w = {s: bars[s].loc[oos_start_date:oos_end_date] for s in symbols}

            # Combined IS+OOS bars for ATR/EMA lookbacks inside each OOS bar
            combined = {
                s: bars[s].loc[:oos_end_date]
                for s in symbols
            }

            # Train HMM on IS data only
            engine = HMMEngine(self.hmm_config)
            try:
                engine.fit(is_feats)
            except Exception as exc:
                logger.error("HMM fit failed (window %d): %s — skipping window", window_idx, exc)
                feat_start += step
                window_idx += 1
                continue

            # Warm up alpha cache with the full IS sequence (causal, forward algorithm)
            engine.predict_regime_filtered(is_feats)

            # Orchestrator: disable built-in suppression; backtester handles threshold
            orchestrator = StrategyOrchestrator(
                {**self.strategy_config, "rebalance_threshold": 0.0},
                engine._regime_infos,
            )

            equity_list: list[float] = []
            regime_list: list[str] = []
            conf_list: list[float] = []
            trade_list: list[TradeRecord] = []
            pending: Optional[dict] = None   # {symbol: target_weight, "_label": str, "_conf": float}

            for i in range(len(oos_feats)):
                date = oos_feats.index[i]

                # Prices for this bar
                close_p = self._prices(oos_bars_w, symbols, date, col="close")
                open_p  = self._prices(oos_bars_w, symbols, date, col="open")

                # ── Execute pending rebalance at today's OPEN ─────────────────
                if pending is not None:
                    nav_open = cash + sum(
                        positions.get(s, 0) * open_p.get(s, close_p.get(s, 0.0))
                        for s in symbols
                    )
                    r_label = pending.pop("_label", "")
                    r_conf  = pending.pop("_conf", 0.0)

                    for s in symbols:
                        tw = pending.get(s, 0.0)
                        fp = open_p.get(s) or close_p.get(s, 0.0)
                        if fp <= 0:
                            continue

                        current_w = (
                            positions.get(s, 0) * fp / nav_open
                            if nav_open > 0 else 0.0
                        )
                        target_shares = int(nav_open * tw / fp)
                        delta = target_shares - positions.get(s, 0)
                        if delta == 0:
                            continue

                        slip = abs(delta) * fp * self.config.slippage_pct
                        cash -= delta * fp + slip

                        realized_pnl = 0.0
                        if delta < 0:
                            # Partial/full sell — FIFO cost basis
                            realized_pnl = (-delta) * (fp - cost_basis.get(s, fp)) - slip
                        elif delta > 0:
                            old_n = positions.get(s, 0)
                            new_n = old_n + delta
                            old_cb = cost_basis.get(s, fp)
                            cost_basis[s] = (old_n * old_cb + delta * fp) / new_n

                        positions[s] = target_shares
                        trade_list.append(TradeRecord(
                            date=date,
                            symbol=s,
                            action="BUY" if delta > 0 else "SELL",
                            qty=delta,
                            fill_price=fp,
                            slippage_cost=slip,
                            alloc_before=current_w,
                            alloc_after=tw,
                            realized_pnl=realized_pnl,
                            regime_label=r_label,
                            confidence=r_conf,
                            window_idx=window_idx,
                        ))
                    pending = None

                # ── NAV at close ──────────────────────────────────────────────
                nav = cash + sum(
                    positions.get(s, 0) * close_p.get(s, 0.0) for s in symbols
                )

                # ── Regime prediction (causal: forward algorithm only) ────────
                regime_state = None
                try:
                    regime_state = engine.predict_current(oos_feats.iloc[[i]])
                except Exception as exc:
                    logger.debug("predict_current at %s: %s", date, exc)

                # ── Strategy signals ─────────────────────────────────────────
                if regime_state is not None:
                    history = {
                        s: combined[s].loc[:date].iloc[-300:]
                        for s in symbols
                        if date in combined[s].index or True
                    }
                    is_flickering = engine.is_flickering()
                    signals = orchestrator.generate_signals(
                        symbols, history, regime_state, is_flickering
                    )

                    if signals:
                        max_concurrent = int(self.risk_config.get("max_concurrent", 5))
                        max_single     = float(self.risk_config.get("max_single_position", 0.20))
                        # Pick top max_concurrent signals by confidence; cap each at
                        # max_single_position (mirrors live risk manager behaviour).
                        top_signals = sorted(
                            signals, key=lambda s: s.confidence, reverse=True
                        )[:max_concurrent]
                        target_w = {
                            sig.symbol: min(sig.position_size_pct * sig.leverage, max_single)
                            for sig in top_signals
                        }
                        # Rebalance if any symbol deviates beyond threshold
                        needs_rb = any(
                            abs(
                                target_w.get(s, 0.0)
                                - (positions.get(s, 0) * close_p.get(s, 0.0) / nav
                                   if nav > 0 else 0.0)
                            ) > self.config.rebalance_threshold
                            for s in symbols
                        )
                        if needs_rb:
                            pending = {**target_w,
                                       "_label": regime_state.confirmed_label,
                                       "_conf": regime_state.probability}

                equity_list.append(nav)
                regime_list.append(
                    regime_state.confirmed_label if regime_state else "UNKNOWN"
                )
                conf_list.append(
                    regime_state.probability if regime_state else 0.0
                )

            oos_idx = oos_feats.index[: len(equity_list)]
            wr = WindowResult(
                window_idx=window_idx,
                is_start=is_feats.index[0],
                is_end=is_end_date,
                oos_start=oos_start_date,
                oos_end=oos_idx[-1] if len(oos_idx) else oos_end_date,
                n_states=engine._n_states,
                equity_slice=pd.Series(equity_list, index=oos_idx, name="equity"),
                trades=trade_list,
                regime_slice=pd.Series(regime_list, index=oos_idx, name="regime"),
                confidence_slice=pd.Series(conf_list, index=oos_idx, name="confidence"),
            )
            windows.append(wr)
            all_equity.append(wr.equity_slice)
            all_regimes.append(wr.regime_slice)
            all_confidence.append(wr.confidence_slice)
            all_trades.extend(trade_list)

            feat_start += step
            window_idx += 1

        equity_curve = pd.concat(all_equity) if all_equity else pd.Series(dtype=float)
        regime_labels = pd.concat(all_regimes) if all_regimes else pd.Series(dtype=str)
        regime_confidence = pd.concat(all_confidence) if all_confidence else pd.Series(dtype=float)

        trades_df = (
            pd.DataFrame([vars(t) for t in all_trades])
            if all_trades
            else pd.DataFrame(columns=[
                "date","symbol","action","qty","fill_price","slippage_cost",
                "alloc_before","alloc_after","realized_pnl","regime_label",
                "confidence","window_idx",
            ])
        )

        benchmarks = {}
        if len(equity_curve) > 0:
            benchmarks = self._compute_benchmarks(
                bars, primary, equity_curve.index
            )

        return BacktestResult(
            equity_curve=equity_curve,
            trades=trades_df,
            regime_labels=regime_labels,
            regime_confidence=regime_confidence,
            windows=windows,
            config=self.config,
            benchmarks=benchmarks,
        )

    # ── Stub-compatible helpers ────────────────────────────────────────────────

    def _run_step(
        self,
        train_bars: dict[str, pd.DataFrame],
        test_bars: dict[str, pd.DataFrame],
        symbols: list[str],
        starting_nav: float,
        starting_positions: dict[str, float],
    ) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
        """Backward-compatible entry point; real logic is inlined in run()."""
        raise NotImplementedError("Use run() directly.")

    def _simulate_fill(
        self,
        symbol: str,
        target_weight: float,
        current_weight: float,
        nav: float,
        bar: pd.Series,
    ) -> tuple[float, float]:
        price = float(bar.get("open", bar["close"]))
        target_shares = int(nav * target_weight / price)
        current_shares = int(nav * current_weight / price)
        delta = target_shares - current_shares
        fill_price = self._apply_slippage(price, "BUY" if delta >= 0 else "SELL")
        return fill_price, float(delta)

    def _apply_slippage(self, price: float, side: str) -> float:
        if side == "BUY":
            return price * (1.0 + self.config.slippage_pct)
        return price * (1.0 - self.config.slippage_pct)

    # ── Private ────────────────────────────────────────────────────────────────

    @staticmethod
    def _prices(
        oos_bars: dict[str, pd.DataFrame],
        symbols: list[str],
        date: pd.Timestamp,
        col: str,
    ) -> dict[str, float]:
        out = {}
        for s in symbols:
            df = oos_bars.get(s)
            if df is None or date not in df.index:
                continue
            row = df.loc[date]
            out[s] = float(row[col] if col in row.index else row["close"])
        return out

    def _align_bars(
        self, bars: dict[str, pd.DataFrame], symbols: list[str]
    ) -> dict[str, pd.DataFrame]:
        common = bars[symbols[0]].index
        for s in symbols[1:]:
            common = common.intersection(bars[s].index)
        return {s: bars[s].loc[common].sort_index() for s in symbols}

    def _build_features(
        self, bars: dict[str, pd.DataFrame], symbols: list[str]
    ) -> pd.DataFrame:
        if len(symbols) == 1:
            return self.feature_eng.build_features(bars[symbols[0]])
        return self.feature_eng.build_multi_asset_features(bars)

    def _compute_benchmarks(
        self,
        bars: dict[str, pd.DataFrame],
        primary: str,
        oos_index: pd.DatetimeIndex,
    ) -> dict[str, pd.Series]:
        close = bars[primary]["close"]
        ic = self.config.initial_capital
        slip = self.config.slippage_pct
        oos_close = close.reindex(oos_index)

        benchmarks: dict[str, pd.Series] = {}

        # Buy-and-hold: hold from OOS start, no costs
        if oos_close.notna().any():
            start_p = float(oos_close.dropna().iloc[0])
            benchmarks["buy_hold"] = (oos_close / start_p * ic).rename("buy_hold")

        # SMA-200 timing: long above SMA, cash below (causal SMA over full history)
        sma200 = close.rolling(200, min_periods=200).mean()
        bh_cash, bh_shares = ic, 0.0
        sma_eq: list[float] = []
        prev_sig: Optional[int] = None
        for date in oos_index:
            if date not in close.index:
                sma_eq.append(sma_eq[-1] if sma_eq else ic)
                continue
            p = float(close.loc[date])
            sma_v = sma200.loc[date] if date in sma200.index else float("nan")
            sig = 1 if (not np.isnan(sma_v) and p > sma_v) else 0
            if sig != prev_sig:
                if sig == 1:
                    bh_shares = bh_cash / (p * (1 + slip))
                    bh_cash = 0.0
                else:
                    bh_cash = bh_shares * p * (1 - slip)
                    bh_shares = 0.0
                prev_sig = sig
            sma_eq.append(bh_cash + bh_shares * p)
        benchmarks["sma_200"] = pd.Series(sma_eq, index=oos_index, name="sma_200")

        # Random baseline (100 seeds, median equity curve)
        n = len(oos_index)
        all_rand = np.zeros((100, n))
        for seed in range(100):
            rng = np.random.default_rng(seed)
            rc, rs = ic, 0.0
            for i, date in enumerate(oos_index):
                if date not in close.index:
                    all_rand[seed, i] = rc + rs * (all_rand[seed, i - 1] if i > 0 else ic)
                    continue
                p = float(close.loc[date])
                if rng.random() < 1 / 20:   # ≈20 rebalances per 126-bar window
                    tw = rng.uniform(0.0, 1.25)
                    nav = rc + rs * p
                    ts = int(nav * tw / p) if p > 0 else 0
                    delta = ts - int(rs)
                    rc -= delta * p + abs(delta) * p * slip
                    rs = float(ts)
                all_rand[seed, i] = rc + rs * p
        benchmarks["random"] = pd.Series(
            np.median(all_rand, axis=0), index=oos_index, name="random"
        )

        return benchmarks
