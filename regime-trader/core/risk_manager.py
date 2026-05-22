"""Position sizing, leverage enforcement, drawdown circuit breakers, and order validation.

The risk manager operates independently of the HMM.  Even if regime detection
fails entirely, circuit breakers catch drawdowns from actual P&L — defense in
depth.  Every check in validate_signal() is a hard gate: approval requires
passing all of them in order.
"""

from __future__ import annotations

import copy
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import pandas as pd

from .regime_strategies import AllocationTarget, Signal

logger = logging.getLogger(__name__)


# ── Hard-coded leverage override conditions (Section 4 — not configurable) ──────

_LEVERAGE_MIN_LIVE_DAYS:    int   = 126     # ≈ 6 calendar months of trading days
_LEVERAGE_MIN_EQUITY:       float = 2_000.0 # account must exceed $2k before leverage is considered
_LEVERAGE_MAX_OPEN:         int   = 3       # fewer than 3 positions open
_LEVERAGE_MAX_FLICKER_RATE: float = 2.0     # switches per rolling window
_LEVERAGE_LOW_VOL_LABELS: frozenset = frozenset({
    "LOW_VOL", "BULL", "STRONG_BULL", "WEAK_BULL", "NEUTRAL",
})
_DEFAULT_LEVERAGE:  float = 1.0
_ELEVATED_LEVERAGE: float = 1.25

# ── Commission model (hard-coded; change requires code review) ──────────────────

_COMMISSION_PER_SIDE: float = 1.00      # $ per trade leg (entry or exit)
_SPREAD_PCT:          float = 0.0005    # 0.05% of mid (one side)
_MIN_COST_THRESHOLD:  float = 0.0025    # reject if total friction > 0.25% of notional

# ── Entry hard-block thresholds ────────────────────────────────────────────────

_MIN_PRICE:         float = 5.00
_MIN_AVG_DAILY_VOL: float = 1_000_000.0
_IPO_LOCKOUT_DAYS:  int   = 180          # 6 months
_DUPLICATE_WINDOW:  int   = 60           # seconds

# ── Correlation thresholds ─────────────────────────────────────────────────────

_CORR_REDUCE:  float = 0.70
_CORR_REJECT:  float = 0.85
_CORR_WINDOW:  int   = 60    # trading days

# ── Gap-risk parameters ────────────────────────────────────────────────────────

_GAP_RISK_MULTIPLE: float = 3.0   # assume stop gaps through at 3x the stop distance
_GAP_RISK_MAX_LOSS: float = 0.02  # 2% of equity

# ── Bid-ask filter ─────────────────────────────────────────────────────────────

_MAX_SPREAD_PCT: float = 0.005   # 0.5% of mid

# ── Regime-level max position fraction (from HMM label metadata) ───────────────

_LABEL_MAX_SIZE: dict[str, float] = {
    "CRASH":       0.12,   # up from 0.10 — inverse ETFs need room
    "STRONG_BEAR": 0.15,   # up from 0.12
    "BEAR":        0.15,   # up from 0.12
    "WEAK_BEAR":   0.15,   # up from 0.13
    "NEUTRAL":     0.18,   # up from 0.15
    "WEAK_BULL":   0.18,   # up from 0.15
    "BULL":        0.20,   # up from 0.15 — matches new max_single_position
    "STRONG_BULL": 0.20,   # up from 0.15
    "EUPHORIA":    0.12,   # kept conservative — late-cycle euphoria is risky
}

# ── Sector map ─────────────────────────────────────────────────────────────────

_SECTOR_MAP: dict[str, str] = {
    "SPY":  "BROAD_MARKET", "QQQ":  "BROAD_MARKET", "IWM":  "BROAD_MARKET",
    "DIA":  "BROAD_MARKET", "VTI":  "BROAD_MARKET",
    "AAPL": "TECHNOLOGY",   "MSFT": "TECHNOLOGY",   "GOOGL": "TECHNOLOGY",
    "GOOG": "TECHNOLOGY",   "META": "TECHNOLOGY",   "CRM":   "TECHNOLOGY",
    "ORCL": "TECHNOLOGY",   "ADBE": "TECHNOLOGY",   "NOW":   "TECHNOLOGY",
    "NVDA": "SEMICONDUCTOR","AMD":  "SEMICONDUCTOR", "INTC":  "SEMICONDUCTOR",
    "QCOM": "SEMICONDUCTOR","MU":   "SEMICONDUCTOR", "AMAT":  "SEMICONDUCTOR",
    "AMZN": "CONSUMER_DISC","TSLA": "CONSUMER_DISC", "HD":    "CONSUMER_DISC",
    "NKE":  "CONSUMER_DISC","MCD":  "CONSUMER_DISC",
    "JPM":  "FINANCIALS",   "BAC":  "FINANCIALS",   "GS":    "FINANCIALS",
    "MS":   "FINANCIALS",   "WFC":  "FINANCIALS",   "BLK":   "FINANCIALS",
    "XOM":  "ENERGY",       "CVX":  "ENERGY",       "SLB":   "ENERGY",
    "JNJ":  "HEALTHCARE",   "PFE":  "HEALTHCARE",   "UNH":   "HEALTHCARE",
    "ABBV": "HEALTHCARE",   "LLY":  "HEALTHCARE",   "MRK":   "HEALTHCARE",
    "VZ":   "TELECOM",      "T":    "TELECOM",       "TMUS":  "TELECOM",
    "GLD":  "COMMODITIES",  "SLV":  "COMMODITIES",  "GDX":   "COMMODITIES",
    "TLT":  "BONDS",        "IEF":  "BONDS",        "AGG":   "BONDS",
    "BND":  "BONDS",        "SHY":  "BONDS",
    # Small-caps — separate sector from large-cap broad market
    "IWM":  "SMALL_CAP",
    # International developed — geographic diversifier
    "EFA":  "INTERNATIONAL",
    # Inverse ETFs — bear-market short proxies; own sector to allow 2 × position
    "SH":   "INVERSE_ETF",  "PSQ":  "INVERSE_ETF",
}

_MAX_SECTOR_EXPOSURE: float = 0.30


# ── Enums ──────────────────────────────────────────────────────────────────────

class CircuitBreakerStatus(Enum):
    CLEAR         = "CLEAR"
    REDUCE_DAILY  = "REDUCE_DAILY"
    HALT_DAILY    = "HALT_DAILY"
    REDUCE_WEEKLY = "REDUCE_WEEKLY"
    HALT_WEEKLY   = "HALT_WEEKLY"
    PEAK_DD_HALT  = "PEAK_DD_HALT"

    def is_halt(self) -> bool:
        return self in {
            CircuitBreakerStatus.HALT_DAILY,
            CircuitBreakerStatus.HALT_WEEKLY,
            CircuitBreakerStatus.PEAK_DD_HALT,
        }

    def is_reduce(self) -> bool:
        return self in {
            CircuitBreakerStatus.REDUCE_DAILY,
            CircuitBreakerStatus.REDUCE_WEEKLY,
        }

    def severity(self) -> int:
        return {
            CircuitBreakerStatus.CLEAR:         0,
            CircuitBreakerStatus.REDUCE_DAILY:  1,
            CircuitBreakerStatus.REDUCE_WEEKLY: 2,
            CircuitBreakerStatus.HALT_DAILY:    3,
            CircuitBreakerStatus.HALT_WEEKLY:   4,
            CircuitBreakerStatus.PEAK_DD_HALT:  5,
        }[self]


# Backward-compatible alias
class RiskBreach(Enum):
    NONE        = auto()
    REDUCE_SIZE = auto()
    HALT        = auto()


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class PositionRecord:
    """Live position with all attributes needed for risk validation."""
    symbol:               str
    shares:               int
    avg_cost:             float
    current_price:        float
    stop_loss:            float
    sector:               str
    avg_daily_volume:     float = 1_000_000.0
    ipo_listing_date:     Optional[pd.Timestamp] = None
    has_pending_earnings: bool  = False
    last_order_time:      Optional[pd.Timestamp] = None
    last_order_direction: Optional[str]          = None  # "LONG" or "FLAT"

    @property
    def market_value(self) -> float:
        return self.shares * self.current_price

    @property
    def stop_breached(self) -> bool:
        """True if price has crossed below the stop — thesis invalidated."""
        return self.current_price <= self.stop_loss


@dataclass
class PortfolioState:
    """Complete portfolio snapshot passed into validate_signal()."""
    equity:                  float
    cash:                    float
    buying_power:            float
    settled_cash:            float
    unsettled_cash:          float
    positions:               dict[str, PositionRecord]   # symbol → record
    daily_pnl:               float
    weekly_pnl:              float
    peak_equity:             float
    circuit_breaker_status:  CircuitBreakerStatus = CircuitBreakerStatus.CLEAR
    flicker_rate:            float = 0.0
    days_since_first_trade:  int   = 0
    cumulative_pnl:          float = 0.0
    max_historical_drawdown: float = 0.0
    has_recovered_from_dd:   bool  = False
    price_history:           Optional[dict[str, pd.DataFrame]] = None  # for correlation

    @property
    def drawdown(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return (self.peak_equity - self.equity) / self.peak_equity

    @property
    def n_open_positions(self) -> int:
        return len(self.positions)


@dataclass
class RiskDecision:
    """Output of validate_signal()."""
    approved:         bool
    modified_signal:  Optional[Signal]    # None when rejected
    rejection_reason: Optional[str]       # None when approved
    modifications:    list[str] = field(default_factory=list)


# Backward-compatible dataclasses kept for existing callers of check_order()

@dataclass
class RiskCheck:
    approved:        bool
    breach:          RiskBreach
    reason:          str
    adjusted_weight: Optional[float] = None


@dataclass
class DrawdownState:
    daily_peak:    float = 0.0
    weekly_peak:   float = 0.0
    all_time_peak: float = 0.0
    daily_dd:      float = 0.0
    weekly_dd:     float = 0.0
    peak_dd:       float = 0.0


# ── CircuitBreaker ─────────────────────────────────────────────────────────────

class CircuitBreaker:
    """Tracks actual P&L drawdowns and fires halts independently of the HMM.

    State is in-memory.  The 10% peak-DD halt additionally writes a lock file
    that must be manually deleted after a 48-hour cooldown and post-mortem review.
    """

    _LOCK_FILE = Path("trading_halted.lock")

    def __init__(self, config: dict, initial_equity: float) -> None:
        self._daily_open:   float = initial_equity
        self._weekly_open:  float = initial_equity
        self._peak:         float = initial_equity
        self._status:       CircuitBreakerStatus = CircuitBreakerStatus.CLEAR
        self._history:      list[dict] = []

        self._daily_dd_reduce  = float(config.get("daily_dd_reduce",  0.02))
        self._daily_dd_halt    = float(config.get("daily_dd_halt",    0.03))
        self._weekly_dd_reduce = float(config.get("weekly_dd_reduce", 0.05))
        self._weekly_dd_halt   = float(config.get("weekly_dd_halt",   0.07))
        self._peak_dd_halt     = float(config.get("max_dd_from_peak", 0.10))

    @property
    def status(self) -> CircuitBreakerStatus:
        return self._status

    def update(
        self,
        equity: float,
        regime_label: str = "UNKNOWN",
        positions_closed: Optional[list[str]] = None,
    ) -> CircuitBreakerStatus:
        """Recalculate drawdowns and fire breakers.  Call after every NAV update."""
        if self._status == CircuitBreakerStatus.PEAK_DD_HALT:
            return self._status  # only unlock() can clear this

        daily_dd  = _dd_fraction(self._daily_open,  equity)
        weekly_dd = _dd_fraction(self._weekly_open, equity)
        peak_dd   = _dd_fraction(self._peak,        equity)

        if equity > self._peak:
            self._peak = equity

        # Evaluate in severity order; take the worst applicable
        new_status = CircuitBreakerStatus.CLEAR
        if peak_dd >= self._peak_dd_halt:
            new_status = CircuitBreakerStatus.PEAK_DD_HALT
        elif daily_dd >= self._daily_dd_halt:
            new_status = CircuitBreakerStatus.HALT_DAILY
        elif weekly_dd >= self._weekly_dd_halt:
            new_status = CircuitBreakerStatus.HALT_WEEKLY
        elif daily_dd >= self._daily_dd_reduce:
            new_status = CircuitBreakerStatus.REDUCE_DAILY
        elif weekly_dd >= self._weekly_dd_reduce:
            new_status = CircuitBreakerStatus.REDUCE_WEEKLY

        # Only log when severity increases
        if new_status.severity() > self._status.severity():
            self._fire(new_status, daily_dd, weekly_dd, peak_dd,
                       equity, regime_label, positions_closed or [])
            if new_status == CircuitBreakerStatus.PEAK_DD_HALT:
                self._write_lock_file(peak_dd, equity, regime_label)

        self._status = new_status
        return self._status

    def check(self) -> CircuitBreakerStatus:
        """Return current status without recalculating.  Also re-checks lock file."""
        if self._LOCK_FILE.exists():
            return CircuitBreakerStatus.PEAK_DD_HALT
        return self._status

    def reset_daily(self, equity: float) -> None:
        """Call at each market open.  Clears daily halts; weekly halts persist."""
        if self._status in {CircuitBreakerStatus.HALT_DAILY,
                             CircuitBreakerStatus.REDUCE_DAILY}:
            self._status = CircuitBreakerStatus.CLEAR
        self._daily_open = equity

    def reset_weekly(self, equity: float) -> None:
        """Call at each Monday market open.  Clears weekly halts."""
        if self._status in {CircuitBreakerStatus.HALT_WEEKLY,
                             CircuitBreakerStatus.REDUCE_WEEKLY}:
            self._status = CircuitBreakerStatus.CLEAR
        self._weekly_open = equity

    def get_history(self) -> list[dict]:
        """Chronological log of every breaker trigger event."""
        return list(self._history)

    def require_unlock_review(self) -> bool:
        """True if the 10% peak-DD halt is active and needs manual intervention."""
        return self._status == CircuitBreakerStatus.PEAK_DD_HALT or self._LOCK_FILE.exists()

    def is_locked(self) -> bool:
        return self._LOCK_FILE.exists()

    def unlock(self, post_mortem: str) -> bool:
        """Attempt to clear the 10% peak-DD halt.

        Returns False if the 48-hour cooldown has not elapsed.
        On success: logs the post-mortem, deletes the lock file, clears status.
        """
        if not self._LOCK_FILE.exists():
            self._status = CircuitBreakerStatus.CLEAR
            return True

        try:
            data = json.loads(self._LOCK_FILE.read_text())
            lock_time = datetime.fromisoformat(data["timestamp"])
            elapsed   = datetime.now(timezone.utc) - lock_time
            if elapsed < timedelta(hours=48):
                remaining = timedelta(hours=48) - elapsed
                logger.warning(
                    "Unlock denied: 48-hour cooldown not elapsed. "
                    "Remaining: %s. Lock acquired at %s.",
                    remaining, data["timestamp"],
                )
                return False
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.error("Corrupt lock file (%s): %s", self._LOCK_FILE, exc)
            return False

        self._history.append({
            "event":       "PEAK_DD_UNLOCKED",
            "post_mortem": post_mortem,
            "timestamp":   datetime.now(timezone.utc).isoformat(),
        })
        self._LOCK_FILE.unlink(missing_ok=True)
        self._status = CircuitBreakerStatus.CLEAR
        logger.info("Peak-DD halt cleared.  Post-mortem: %s", post_mortem)
        return True

    # ── Private ────────────────────────────────────────────────────────────────

    def _fire(
        self,
        status: CircuitBreakerStatus,
        daily_dd: float,
        weekly_dd: float,
        peak_dd: float,
        equity: float,
        regime_label: str,
        positions_closed: list[str],
    ) -> None:
        entry = {
            "event":            status.value,
            "daily_dd":         round(daily_dd, 6),
            "weekly_dd":        round(weekly_dd, 6),
            "peak_dd":          round(peak_dd, 6),
            "equity":           round(equity, 2),
            "regime_label":     regime_label,
            "positions_closed": positions_closed,
            "timestamp":        datetime.now(timezone.utc).isoformat(),
            "post_mortem":      "",   # populated at unlock() for PEAK_DD_HALT
        }
        self._history.append(entry)
        logger.warning(
            "CIRCUIT BREAKER %s | daily_dd=%.2f%% weekly_dd=%.2f%% "
            "peak_dd=%.2f%% equity=%.2f regime=%s closed=%s",
            status.value,
            daily_dd * 100, weekly_dd * 100, peak_dd * 100,
            equity, regime_label, positions_closed,
        )

    def _write_lock_file(
        self, peak_dd: float, equity: float, regime_label: str
    ) -> None:
        if self._LOCK_FILE.exists():
            return  # preserve original trigger timestamp
        payload = {
            "event":          "PEAK_DD_HALT",
            "peak_dd":        round(peak_dd, 6),
            "equity":         round(equity, 2),
            "regime_label":   regime_label,
            "timestamp":      datetime.now(timezone.utc).isoformat(),
            "cooldown_hours": 48,
            "post_mortem":    "",
        }
        self._LOCK_FILE.write_text(json.dumps(payload, indent=2))
        logger.critical(
            "PEAK DD HALT: %.2f%% drawdown from peak. "
            "Lock file written to '%s'. "
            "Manual review required; delete after 48-hour cooldown.",
            peak_dd * 100, self._LOCK_FILE,
        )


# ── LeverageGate ───────────────────────────────────────────────────────────────

class LeverageGate:
    """Hard-coded leverage override rules — deliberately not configurable.

    Returns 1.0x until every condition in Section 4 is satisfied simultaneously.
    Regulatory access (FINRA PDT elimination, June 2026) does not equal economic
    readiness — the 1.0x default is deliberate.
    """

    def evaluate(
        self,
        portfolio_state: PortfolioState,
        regime_label: str,
        circuit_breaker: CircuitBreaker,
    ) -> tuple[float, list[str]]:
        """Return (max_leverage, failed_conditions).

        All conditions must pass for 1.25x; any failure returns 1.0x.
        """
        failures: list[str] = []

        if portfolio_state.equity < _LEVERAGE_MIN_EQUITY:
            failures.append(
                f"equity ${portfolio_state.equity:.0f} < ${_LEVERAGE_MIN_EQUITY:.0f} minimum "
                f"(must exceed $2k before leverage is considered)"
            )

        if portfolio_state.days_since_first_trade < _LEVERAGE_MIN_LIVE_DAYS:
            failures.append(
                f"live trading < {_LEVERAGE_MIN_LIVE_DAYS} days "
                f"({portfolio_state.days_since_first_trade} actual)"
            )

        if portfolio_state.cumulative_pnl <= 0:
            failures.append(
                f"cumulative P&L not positive ({portfolio_state.cumulative_pnl:+.2f})"
            )

        if not portfolio_state.has_recovered_from_dd:
            failures.append("no completed drawdown-and-recovery cycle")

        if regime_label.upper() not in _LEVERAGE_LOW_VOL_LABELS:
            failures.append(f"not a low-vol regime ({regime_label})")

        if circuit_breaker.status != CircuitBreakerStatus.CLEAR:
            failures.append(f"active circuit breaker: {circuit_breaker.status.value}")

        if portfolio_state.n_open_positions >= _LEVERAGE_MAX_OPEN:
            failures.append(
                f"{portfolio_state.n_open_positions} positions open "
                f"(require < {_LEVERAGE_MAX_OPEN})"
            )

        if portfolio_state.flicker_rate > _LEVERAGE_MAX_FLICKER_RATE:
            failures.append(
                f"flicker rate {portfolio_state.flicker_rate:.1f} > "
                f"{_LEVERAGE_MAX_FLICKER_RATE}"
            )

        if failures:
            return _DEFAULT_LEVERAGE, failures
        return _ELEVATED_LEVERAGE, []


# ── RiskManager ────────────────────────────────────────────────────────────────

class RiskManager:
    """Central risk gatekeeper with absolute veto power over every signal.

    The HMM controls *which* regime we're in; the RiskManager controls *whether*
    we trade and *how much*.  It has absolute veto power — a rejected signal is
    never passed to the broker, regardless of HMM confidence.
    """

    def __init__(self, config: dict, initial_capital: float) -> None:
        """
        Args:
            config: The ``risk`` section of settings.yaml.
            initial_capital: Starting NAV; seeds all drawdown peaks.
        """
        self._cfg             = config
        self._initial_capital = initial_capital
        self._max_exposure    = float(config.get("max_exposure",        0.80))
        self._max_single_pos  = float(config.get("max_single_position", 0.15))
        self._max_risk_per    = float(config.get("max_risk_per_trade",  0.01))
        self._max_concurrent  = int(config.get("max_concurrent",        3))
        self._max_daily_trades = int(config.get("max_daily_trades",     5))

        self._circuit       = CircuitBreaker(config, initial_capital)
        self._leverage_gate = LeverageGate()

        self._recent_orders: dict[tuple[str, str], datetime] = {}
        self._daily_trade_count: int = 0

        # Backward-compat state
        self.nav          = initial_capital
        self._halt_active = False
        self._dd_state    = DrawdownState(
            daily_peak=initial_capital,
            weekly_peak=initial_capital,
            all_time_peak=initial_capital,
        )

    # ── Properties ─────────────────────────────────────────────────────────────

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit

    # ── Primary interface ───────────────────────────────────────────────────────

    def validate_signal(
        self,
        signal: Signal,
        portfolio_state: PortfolioState,
    ) -> RiskDecision:
        """Run all risk checks in order; return an approved or rejected decision.

        Flat (close) signals pass through immediately — risk manager only
        gates entries and additions.

        Checks (in priority order):
         1. Peak-DD lock file
         2. Circuit breaker (halt or reduce)
         3. Hard entry blocks (price, IPO age, ADV, earnings, daily trade limit)
         4. Stop-loss present and valid
         5. Duplicate order within 60s
         6. Averaging down past stop
         7. Position size from 1% risk rule (capped by regime and portfolio limits)
         8. Overnight gap-risk cap (3x stop gap ≤ 2% of equity)
         9. Minimum position economics (commissions + spread ≤ 0.25% of notional)
        10. Buying power and bid-ask spread
        11. Correlation with existing positions
        12. Portfolio limits (concurrent, single-pos, exposure, sector)
        13. Leverage gate
        """
        if signal.direction == "FLAT":
            return RiskDecision(
                approved=True, modified_signal=signal, rejection_reason=None
            )

        mods: list[str] = []
        sig = _clone_signal(signal)
        equity = portfolio_state.equity

        # 1. Peak-DD lock file (survives process restarts)
        if self._circuit.is_locked():
            return _reject(
                "Peak-DD halt active: trading_halted.lock exists. "
                "Delete after 48-hour cooldown and full post-mortem review."
            )

        # 2. Circuit breaker
        cb = self._circuit.check()
        if cb.is_halt():
            return _reject(f"Circuit breaker HALT: {cb.value}")
        if cb.is_reduce():
            orig = sig.position_size_pct
            sig.position_size_pct = round(orig * 0.5, 4)
            sig.reasoning += f" [RISK: {cb.value} — size halved]"
            mods.append(f"size {orig:.3f} → {sig.position_size_pct:.3f} ({cb.value})")

        # 3. Hard entry blocks
        reason = self._check_hard_blocks(sig)
        if reason:
            return _reject(reason)

        # 4. Stop-loss required
        reason = self._check_stop_loss(sig)
        if reason:
            return _reject(reason)

        # 5. Duplicate order
        reason = self._check_duplicate(sig)
        if reason:
            return _reject(reason)

        # 6. Never average down past stop
        reason = self._check_averaging_down(sig, portfolio_state)
        if reason:
            return _reject(reason)

        # 7. Position size: 1% risk rule → regime cap → portfolio cap
        risk_size  = self._risk_based_size(sig, equity)
        regime_cap = _label_max_size(sig.regime_name)
        target     = min(risk_size, regime_cap, self._max_single_pos)
        if abs(target - sig.position_size_pct) > 0.001:
            mods.append(
                f"size {sig.position_size_pct:.3f} → {target:.3f} "
                f"(1%-risk rule / regime cap / single-pos cap)"
            )
            sig.position_size_pct = round(target, 4)

        # 8. Overnight gap-risk cap
        gap_cap = self._gap_risk_cap(sig, equity)
        if sig.position_size_pct > gap_cap + 0.0005:
            mods.append(
                f"gap-risk cap: {sig.position_size_pct:.3f} → {gap_cap:.3f} "
                f"(3x gap-through ≤ 2% equity)"
            )
            sig.position_size_pct = round(gap_cap, 4)

        # 9. Minimum position economics
        reason = self._check_min_position(sig, equity)
        if reason:
            return _reject(reason)

        # 10. Buying power and spread
        reason = self._check_buying_power(sig, portfolio_state)
        if reason:
            return _reject(reason)

        # 11. Correlation
        adj_size, corr_reason = self._check_correlation(sig, portfolio_state)
        if corr_reason:
            return _reject(corr_reason)
        if abs(adj_size - sig.position_size_pct) > 0.001:
            mods.append(
                f"correlation reduce: {sig.position_size_pct:.3f} → {adj_size:.3f}"
            )
            sig.position_size_pct = round(adj_size, 4)

        # 12. Portfolio limits (concurrent, single, exposure, sector)
        reason = self._check_portfolio_limits(sig, portfolio_state)
        if reason:
            return _reject(reason)

        # 13. Leverage gate
        max_lev, lev_failures = self._leverage_gate.evaluate(
            portfolio_state, sig.regime_name, self._circuit
        )
        if sig.leverage > max_lev:
            mods.append(
                f"leverage {sig.leverage}x → {max_lev}x "
                f"({'; '.join(lev_failures[:2])})"
            )
            sig.leverage = max_lev

        # Record for duplicate detection and daily count
        self._record_order(sig)
        self._daily_trade_count += 1

        if mods:
            logger.info("RISK MODIFICATIONS for %s: %s", sig.symbol, " | ".join(mods))

        return RiskDecision(
            approved=True,
            modified_signal=sig,
            rejection_reason=None,
            modifications=mods,
        )

    def update_equity(
        self,
        equity: float,
        regime_label: str = "UNKNOWN",
        positions_closed: Optional[list[str]] = None,
    ) -> CircuitBreakerStatus:
        """Update NAV and refresh circuit breaker.  Call after every bar close."""
        self.nav = equity
        return self._circuit.update(equity, regime_label, positions_closed)

    def reset_daily(self, equity: float) -> None:
        """Call at each market open."""
        self._circuit.reset_daily(equity)
        self._daily_trade_count = 0
        self._dd_state.daily_peak = equity

    def reset_weekly(self, equity: float) -> None:
        """Call at each Monday market open."""
        self._circuit.reset_weekly(equity)
        self._dd_state.weekly_peak = equity

    def record_fill(self) -> None:
        """Increment daily trade counter on confirmed broker fill."""
        self._daily_trade_count += 1

    # ── Private checks ─────────────────────────────────────────────────────────

    def _check_hard_blocks(self, sig: Signal) -> Optional[str]:
        if sig.entry_price < _MIN_PRICE:
            return (
                f"Hard block: {sig.symbol} price ${sig.entry_price:.2f} "
                f"< ${_MIN_PRICE:.2f} minimum"
            )

        adv = sig.metadata.get("avg_daily_volume")
        if adv is not None and float(adv) < _MIN_AVG_DAILY_VOL:
            return (
                f"Hard block: {sig.symbol} avg daily volume {float(adv):,.0f} "
                f"< {_MIN_AVG_DAILY_VOL:,.0f} shares"
            )

        ipo_date = sig.metadata.get("ipo_listing_date")
        if ipo_date is not None:
            days_listed = (pd.Timestamp.now() - pd.Timestamp(ipo_date)).days
            if days_listed < _IPO_LOCKOUT_DAYS:
                return (
                    f"Hard block: {sig.symbol} IPO lockout — "
                    f"{days_listed} days since listing (< {_IPO_LOCKOUT_DAYS})"
                )

        if sig.metadata.get("has_pending_earnings", False):
            return (
                f"Hard block: {sig.symbol} has a scheduled earnings announcement "
                f"(implied-vol crush and gap risk are asymmetric for undersized accounts)"
            )

        if self._daily_trade_count >= self._max_daily_trades:
            return (
                f"Hard block: daily trade limit ({self._max_daily_trades}) reached "
                f"({self._daily_trade_count} fills today)"
            )

        return None

    def _check_stop_loss(self, sig: Signal) -> Optional[str]:
        if sig.stop_loss <= 0:
            return (
                f"Rejected: {sig.symbol} has no stop loss. "
                "A trade without a written stop is not a trade, it is a hope."
            )
        if sig.stop_loss >= sig.entry_price:
            return (
                f"Rejected: stop_loss {sig.stop_loss:.4f} >= "
                f"entry_price {sig.entry_price:.4f} for {sig.symbol} LONG"
            )
        return None

    def _check_duplicate(self, sig: Signal) -> Optional[str]:
        key  = (sig.symbol, sig.direction)
        last = self._recent_orders.get(key)
        if last is not None:
            elapsed = (datetime.now(timezone.utc) - last).total_seconds()
            if elapsed < _DUPLICATE_WINDOW:
                return (
                    f"Duplicate: {sig.symbol} {sig.direction} submitted "
                    f"{elapsed:.0f}s ago (block window={_DUPLICATE_WINDOW}s)"
                )
        return None

    def _check_averaging_down(
        self, sig: Signal, state: PortfolioState
    ) -> Optional[str]:
        existing = state.positions.get(sig.symbol)
        if existing is None or sig.direction != "LONG":
            return None
        if existing.stop_breached:
            return (
                f"Hard block: averaging down past stop — {sig.symbol} "
                f"current {existing.current_price:.4f} <= stop {existing.stop_loss:.4f}. "
                "Original thesis invalidated; adding to a loser past its stop is rejected."
            )
        return None

    def _risk_based_size(self, sig: Signal, equity: float) -> float:
        """Fixed-fractional sizing: (equity × max_risk%) / stop_distance_per_share."""
        stop_dist = sig.entry_price - sig.stop_loss
        if stop_dist <= 0 or equity <= 0:
            return sig.position_size_pct
        dollar_risk  = equity * self._max_risk_per
        max_shares   = dollar_risk / stop_dist
        max_notional = max_shares * sig.entry_price
        return min(max_notional / equity, sig.position_size_pct)

    def _gap_risk_cap(self, sig: Signal, equity: float) -> float:
        """Size where a 3x overnight gap-through equals 2% of equity."""
        stop_dist = sig.entry_price - sig.stop_loss
        if stop_dist <= 0 or equity <= 0:
            return sig.position_size_pct
        max_loss     = _GAP_RISK_MAX_LOSS * equity
        max_shares   = max_loss / (_GAP_RISK_MULTIPLE * stop_dist)
        cap_notional = max_shares * sig.entry_price
        return min(cap_notional / equity, sig.position_size_pct)

    def _check_min_position(self, sig: Signal, equity: float) -> Optional[str]:
        notional     = sig.position_size_pct * equity
        if notional <= 0:
            return f"Rejected: zero-size position for {sig.symbol}"
        friction     = _COMMISSION_PER_SIDE * 2 + _SPREAD_PCT * notional * 2
        threshold    = _MIN_COST_THRESHOLD * notional
        if friction > threshold:
            return (
                f"Minimum position rejected for {sig.symbol}: "
                f"friction ${friction:.2f} > {_MIN_COST_THRESHOLD:.2%} "
                f"of notional ${notional:,.0f}. Increase allocation or skip."
            )
        return None

    def _check_buying_power(
        self, sig: Signal, state: PortfolioState
    ) -> Optional[str]:
        needed = sig.position_size_pct * state.equity
        if needed > state.buying_power:
            return (
                f"Insufficient buying power for {sig.symbol}: "
                f"need ${needed:,.2f}, "
                f"available ${state.buying_power:,.2f} "
                f"(settled ${state.settled_cash:,.2f} "
                f"+ unsettled ${state.unsettled_cash:,.2f})"
            )
        spread_pct = sig.metadata.get("bid_ask_spread_pct")
        if spread_pct is not None and float(spread_pct) > _MAX_SPREAD_PCT:
            return (
                f"Bid-ask spread {float(spread_pct):.3%} > "
                f"{_MAX_SPREAD_PCT:.1%} threshold for {sig.symbol}"
            )
        return None

    def _check_correlation(
        self, sig: Signal, state: PortfolioState
    ) -> tuple[float, Optional[str]]:
        """Return (adjusted_size_pct, rejection_reason)."""
        if not state.positions or state.price_history is None:
            return sig.position_size_pct, None
        hist = state.price_history
        if sig.symbol not in hist:
            return sig.position_size_pct, None

        new_close = _extract_close(hist[sig.symbol])
        max_corr  = 0.0

        for sym, _pos in state.positions.items():
            if sym == sig.symbol or sym not in hist:
                continue
            ex_close = _extract_close(hist[sym])
            aligned  = (
                pd.concat([new_close.rename("a"), ex_close.rename("b")], axis=1)
                .dropna()
                .tail(_CORR_WINDOW)
            )
            if len(aligned) < 20:
                continue
            corr = float(aligned["a"].corr(aligned["b"]))
            if corr > max_corr:
                max_corr = corr

        if max_corr >= _CORR_REJECT:
            return sig.position_size_pct, (
                f"Correlation rejection: {sig.symbol} has {max_corr:.2f} pairwise "
                f"correlation with an existing position "
                f"(threshold={_CORR_REJECT:.2f})"
            )

        if max_corr >= _CORR_REDUCE:
            reduced = round(sig.position_size_pct * 0.5, 4)
            logger.info(
                "Correlation reduce: %s corr=%.2f >= %.2f; size %.3f → %.3f",
                sig.symbol, max_corr, _CORR_REDUCE,
                sig.position_size_pct, reduced,
            )
            return reduced, None

        return sig.position_size_pct, None

    def _check_portfolio_limits(
        self, sig: Signal, state: PortfolioState
    ) -> Optional[str]:
        # Max concurrent positions (new positions only)
        is_new = sig.symbol not in state.positions
        if is_new and state.n_open_positions >= self._max_concurrent:
            return (
                f"Max concurrent positions ({self._max_concurrent}) reached "
                f"({state.n_open_positions} open)"
            )

        # Single-position cap (should already be capped in step 7, belt-and-suspenders)
        if sig.position_size_pct > self._max_single_pos:
            return (
                f"Single-position limit ({self._max_single_pos:.0%}) exceeded "
                f"for {sig.symbol}: {sig.position_size_pct:.2%}"
            )

        # Max gross long exposure
        existing_exposure = sum(
            pos.market_value
            for sym, pos in state.positions.items()
            if sym != sig.symbol
        ) / state.equity if state.equity > 0 else 0.0
        total_exposure = existing_exposure + sig.position_size_pct
        if total_exposure > self._max_exposure:
            return (
                f"Max exposure ({self._max_exposure:.0%}) exceeded: "
                f"existing {existing_exposure:.2%} + proposed {sig.position_size_pct:.2%} "
                f"= {total_exposure:.2%} for {sig.symbol}"
            )

        # Sector concentration
        return self._check_sector(sig, state)

    def _check_sector(self, sig: Signal, state: PortfolioState) -> Optional[str]:
        sector = _SECTOR_MAP.get(sig.symbol, "UNKNOWN")
        if sector == "UNKNOWN":
            return None  # can't check without sector mapping

        sector_total = sig.position_size_pct
        for sym, pos in state.positions.items():
            if sym == sig.symbol:
                continue
            if _SECTOR_MAP.get(sym, "UNKNOWN") == sector:
                sector_total += (
                    pos.market_value / state.equity if state.equity > 0 else 0.0
                )

        if sector_total > _MAX_SECTOR_EXPOSURE:
            return (
                f"Sector concentration: {sector} would reach "
                f"{sector_total:.2%} > {_MAX_SECTOR_EXPOSURE:.0%} limit "
                f"(correlated names in the same sector are one bet, not many)"
            )
        return None

    def _record_order(self, sig: Signal) -> None:
        self._recent_orders[(sig.symbol, sig.direction)] = datetime.now(timezone.utc)

    # ── Backward-compatible interface ───────────────────────────────────────────

    def check_order(
        self,
        target: AllocationTarget,
        current_positions: dict[str, float],
        nav: float,
    ) -> RiskCheck:
        """Legacy single-call validation for callers that use AllocationTarget."""
        if self._halt_active or self._circuit.check().is_halt():
            return RiskCheck(
                approved=False, breach=RiskBreach.HALT,
                reason="circuit breaker halt active",
            )
        if self._daily_trade_count >= self._max_daily_trades:
            return RiskCheck(
                approved=False, breach=RiskBreach.HALT,
                reason=f"daily trade limit ({self._max_daily_trades}) reached",
            )
        current_weight = sum(current_positions.values())
        if current_weight + target.target_weight > self._max_exposure:
            return RiskCheck(
                approved=False, breach=RiskBreach.HALT,
                reason=(
                    f"max exposure ({self._max_exposure:.0%}) exceeded: "
                    f"{current_weight:.2%} + {target.target_weight:.2%}"
                ),
            )
        if target.target_weight > self._max_single_pos:
            adj = self._max_single_pos
            return RiskCheck(
                approved=True, breach=RiskBreach.REDUCE_SIZE,
                reason=f"single-position cap applied",
                adjusted_weight=adj,
            )
        return RiskCheck(
            approved=True, breach=RiskBreach.NONE,
            reason="", adjusted_weight=target.target_weight,
        )

    def update_nav(self, new_nav: float) -> RiskBreach:
        """Backward-compatible NAV update; use update_equity() for new code."""
        status = self.update_equity(new_nav)
        self._halt_active = status.is_halt()
        if status.is_halt():
            return RiskBreach.HALT
        if status.is_reduce():
            return RiskBreach.REDUCE_SIZE
        return RiskBreach.NONE

    def _compute_drawdowns(self, new_nav: float) -> None:
        self._dd_state.daily_dd  = _dd_fraction(self._dd_state.daily_peak,     new_nav)
        self._dd_state.weekly_dd = _dd_fraction(self._dd_state.weekly_peak,    new_nav)
        self._dd_state.peak_dd   = _dd_fraction(self._dd_state.all_time_peak,  new_nav)
        if new_nav > self._dd_state.all_time_peak:
            self._dd_state.all_time_peak = new_nav

    def _position_size(self, target_weight: float, nav: float) -> float:
        return min(target_weight, self._max_single_pos)

    def _check_exposure(
        self, new_weight: float, current_positions: dict[str, float]
    ) -> bool:
        return sum(current_positions.values()) + new_weight <= self._max_exposure


# ── Module-level helpers ───────────────────────────────────────────────────────

def _clone_signal(sig: Signal) -> Signal:
    """Shallow copy; metadata dict is shared (not mutated in validation)."""
    return copy.copy(sig)


def _label_max_size(regime_name: str) -> float:
    return _LABEL_MAX_SIZE.get(regime_name.upper(), 0.15)


def _dd_fraction(peak: float, current: float) -> float:
    if peak <= 0:
        return 0.0
    return max(0.0, (peak - current) / peak)


def _extract_close(df: pd.DataFrame) -> pd.Series:
    if "close" in df.columns:
        return df["close"]
    return df.iloc[:, 0]


def _reject(reason: str) -> RiskDecision:
    logger.warning("RISK REJECTION: %s", reason)
    return RiskDecision(
        approved=False,
        modified_signal=None,
        rejection_reason=reason,
    )
