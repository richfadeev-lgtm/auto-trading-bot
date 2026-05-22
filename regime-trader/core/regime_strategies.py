"""Volatility-regime-based allocation strategies."""

from __future__ import annotations

import logging
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from .hmm_engine import RegimeInfo, RegimeState

logger = logging.getLogger(__name__)


# ── Signal ─────────────────────────────────────────────────────────────────────

@dataclass
class Signal:
    """Position target for one symbol, output by a strategy."""
    symbol: str
    direction: str                  # "LONG" or "FLAT"
    confidence: float
    entry_price: float
    stop_loss: float
    take_profit: Optional[float]
    position_size_pct: float        # fraction of portfolio NAV (normally 0.60–0.95)
    leverage: float                 # 1.0 or 1.25
    regime_id: int
    regime_name: str
    regime_probability: float
    timestamp: pd.Timestamp
    reasoning: str
    strategy_name: str
    metadata: dict = field(default_factory=dict)


# ── Legacy AllocationTarget ────────────────────────────────────────────────────

@dataclass
class AllocationTarget:
    """Backward-compatible allocation target; prefer Signal for new code."""
    symbol: str
    target_weight: float        # fraction of NAV; sum across all positions ≤ max_exposure
    leverage: float             # per-position notional multiplier
    regime_label: str           # confirmed regime label string
    has_trend: bool


# ── Symbols with special regime-directional behaviour ─────────────────────────

# These ETFs profit from market declines — go LONG in bear/crash regimes,
# FLAT in all others (holding them in a bull market loses money).
INVERSE_ETFS: frozenset[str] = frozenset({"SH", "PSQ"})


# ── Technical indicator helpers ────────────────────────────────────────────────

def _compute_atr(bars: pd.DataFrame, window: int = 14) -> float:
    """Wilder ATR (absolute, not normalised) for the latest bar."""
    tr = pd.concat([
        bars["high"] - bars["low"],
        (bars["high"] - bars["close"].shift(1)).abs(),
        (bars["low"]  - bars["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    return float(tr.ewm(alpha=1.0 / window, adjust=False).mean().iloc[-1])


def _compute_ema50(bars: pd.DataFrame) -> float:
    """50-period exponential moving average of close."""
    return float(bars["close"].ewm(span=50, adjust=False).mean().iloc[-1])


# ── Volatility-targeted position sizing ────────────────────────────────────────

_SPY_ANNUAL_VOL     = 0.15   # reference vol; SPY ~15% historically
_MAX_SINGLE_POS     = 0.20   # hard per-position cap; mirrors risk config
_MIN_SINGLE_POS     = 0.02   # never drop below 2% (avoids ghost positions)
_VOL_WINDOW         = 60     # bars for realized vol estimate (~3 months daily)


def _compute_realized_vol(bars: pd.DataFrame) -> float:
    """Annualized 60-day realized vol from daily close returns.
    Falls back to SPY reference if fewer than 20 bars are available.
    """
    rets = bars["close"].pct_change().dropna()
    n = min(len(rets), _VOL_WINDOW)
    if n < 20:
        return _SPY_ANNUAL_VOL
    return float(rets.tail(n).std() * math.sqrt(252))


def _vol_sized(bars: pd.DataFrame, regime_fraction: float) -> float:
    """Vol-targeted position size as a fraction of portfolio NAV.

    Scales SPY-equivalent size (regime_fraction * _MAX_SINGLE_POS) inversely by
    the symbol's realized vol relative to SPY.  A stock twice as volatile as SPY
    gets half the allocation.

    regime_fraction: 1.0 = fully invested, 0.40 = HighVol defensive.
    Returns a value in [_MIN_SINGLE_POS, _MAX_SINGLE_POS].
    """
    vol = _compute_realized_vol(bars)
    raw = regime_fraction * _MAX_SINGLE_POS * (_SPY_ANNUAL_VOL / max(vol, 0.01))
    return round(min(max(raw, _MIN_SINGLE_POS), _MAX_SINGLE_POS), 4)


# ── Abstract base ──────────────────────────────────────────────────────────────

class BaseStrategy(ABC):
    """One strategy per volatility-regime tier."""

    name: str = "BaseStrategy"

    @abstractmethod
    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        """Return a position target for ``symbol``, or None if bars are insufficient.

        Args:
            symbol: Ticker.
            bars: OHLCV DataFrame with columns [open, high, low, close, volume],
                  sorted ascending.  Must have ≥ 50 rows.
            regime_state: Current HMM-filtered regime estimate.
        """


# ── Concrete strategies ────────────────────────────────────────────────────────

class LowVolBullStrategy(BaseStrategy):
    """Lowest-volatility third of regimes: fully invested with modest leverage.

    Calm markets trend upward ~70% of the time.  1.25x leverage compounds
    those gains; the wide stop (3 ATR) gives the position room to breathe
    without being shaken out by normal intraday noise.
    """

    name = "LowVolBullStrategy"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        if symbol in INVERSE_ETFS:
            return None   # inverse ETFs lose money in bull regimes

        if len(bars) < 50:
            return None

        price    = float(bars["close"].iloc[-1])
        atr      = _compute_atr(bars)
        ema50    = _compute_ema50(bars)
        stop     = max(price - 3.0 * atr, ema50 - 0.5 * atr)
        size_pct = _vol_sized(bars, regime_fraction=1.0)

        return Signal(
            symbol=symbol,
            direction="LONG",
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=round(stop, 4),
            take_profit=None,
            position_size_pct=size_pct,
            leverage=1.0,
            regime_id=regime_state.state_id,
            regime_name=regime_state.confirmed_label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=(
                f"Low-vol regime: vol-sized={size_pct:.1%} (1.0x regime). "
                f"Stop=max(price-3ATR, EMA50-0.5ATR)={stop:.2f}"
            ),
            strategy_name=self.name,
        )


class MidVolCautiousStrategy(BaseStrategy):
    """Middle-volatility third: stay fully invested if trend is intact, cut if broken.

    Price above the 50 EMA is a cheap, robust trend filter.  When the trend
    holds, we stay at full weight; when it breaks, reducing to 60% preserves
    capital while keeping a meaningful position in case of a quick recovery.
    """

    name = "MidVolCautiousStrategy"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        if symbol in INVERSE_ETFS:
            return None   # inverse ETFs lose money in neutral/mid-vol regimes

        if len(bars) < 50:
            return None

        price     = float(bars["close"].iloc[-1])
        atr       = _compute_atr(bars)
        ema50     = _compute_ema50(bars)
        stop      = ema50 - 0.5 * atr
        has_trend = price > ema50

        if has_trend:
            size_pct = _vol_sized(bars, regime_fraction=0.90)
            detail   = f"trend intact (price > EMA50): vol-sized={size_pct:.1%} (0.9x)"
        else:
            size_pct = _vol_sized(bars, regime_fraction=0.55)
            detail   = f"trend broken (price < EMA50): vol-sized={size_pct:.1%} (0.55x)"

        return Signal(
            symbol=symbol,
            direction="LONG",
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=round(stop, 4),
            take_profit=None,
            position_size_pct=size_pct,
            leverage=1.0,
            regime_id=regime_state.state_id,
            regime_name=regime_state.confirmed_label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=f"Mid-vol regime: {detail}. Stop=EMA50-0.5ATR={stop:.2f}",
            strategy_name=self.name,
            metadata={"has_trend": has_trend},
        )


class HighVolDefensiveStrategy(BaseStrategy):
    """Highest-volatility third: 60% exposure with a wider stop to catch V-rebounds.

    The worst drawdowns cluster in high-vol spikes, so we cut exposure to
    preserve capital.  Staying 60% long (not flat) is deliberate: crashes
    often end in sharp V-shaped recoveries that are missed by fully defensive
    strategies that need time to re-enter.  A wider stop (EMA50 - 1 ATR)
    avoids getting stopped out by vol noise during the rebound.
    """

    name = "HighVolDefensiveStrategy"

    def generate_signal(
        self,
        symbol: str,
        bars: pd.DataFrame,
        regime_state: RegimeState,
    ) -> Optional[Signal]:
        if len(bars) < 50:
            return None

        price = float(bars["close"].iloc[-1])
        atr   = _compute_atr(bars)
        ema50 = _compute_ema50(bars)

        if symbol in INVERSE_ETFS:
            # In bear/crash regimes, go LONG inverse ETFs — they profit as the
            # market falls, turning a defensive stance into an active short proxy.
            stop     = max(price - 3.0 * atr, price * 0.90)   # 10% hard floor
            size_pct = _vol_sized(bars, regime_fraction=0.50)
            return Signal(
                symbol=symbol,
                direction="LONG",
                confidence=regime_state.probability,
                entry_price=price,
                stop_loss=round(stop, 4),
                take_profit=None,
                position_size_pct=size_pct,
                leverage=1.0,
                regime_id=regime_state.state_id,
                regime_name=regime_state.confirmed_label,
                regime_probability=regime_state.probability,
                timestamp=regime_state.timestamp,
                reasoning=(
                    f"High-vol regime: inverse ETF LONG, vol-sized={size_pct:.1%} (0.5x). "
                    f"Stop=max(price-3ATR, price*0.90)={stop:.2f}"
                ),
                strategy_name=self.name,
                metadata={"inverse_etf": True},
            )

        # Regular symbols: stay partially invested to catch V-shaped recoveries.
        # Vol-targeting means high-vol stocks (TSLA, NVDA) get very small defensive
        # positions while lower-vol diversifiers (TLT, GLD) get more weight.
        stop     = ema50 - 1.0 * atr
        size_pct = _vol_sized(bars, regime_fraction=0.40)
        return Signal(
            symbol=symbol,
            direction="LONG",
            confidence=regime_state.probability,
            entry_price=price,
            stop_loss=round(stop, 4),
            take_profit=None,
            position_size_pct=size_pct,
            leverage=1.0,
            regime_id=regime_state.state_id,
            regime_name=regime_state.confirmed_label,
            regime_probability=regime_state.probability,
            timestamp=regime_state.timestamp,
            reasoning=(
                f"High-vol regime: vol-sized={size_pct:.1%} (0.4x) preserves capital "
                f"and catches V-rebounds. Stop=EMA50-ATR={stop:.2f}"
            ),
            strategy_name=self.name,
        )


# ── Orchestrator ───────────────────────────────────────────────────────────────

class StrategyOrchestrator:
    """Maps regime_id → strategy via volatility rank; generates signals for a universe.

    Volatility rank is computed independently of HMM return-based labels.
    "BULL" does not imply low vol — the sort on expected_volatility is what
    determines which strategy tier each regime falls into.

    Uncertainty mode (probability < min_confidence or is_flickering):
        all position sizes are halved and leverage is forced to 1.0.

    Rebalance suppression:
        a signal is not emitted if the new target size differs from the
        previously emitted size by less than ``rebalance_threshold`` (default 10%).
        This limits churn from minor probability fluctuations.
    """

    _DEFAULT_MIN_CONFIDENCE:    float = 0.55
    _DEFAULT_REBALANCE_THRESH:  float = 0.10

    def __init__(
        self,
        config: dict,
        regime_infos: dict[int, RegimeInfo],
        trade_memory: Optional[object] = None,   # TradeMemory | None
    ) -> None:
        """
        Args:
            config:        The ``strategy`` section of settings.yaml.
            regime_infos:  Mapping of regime_id -> RegimeInfo from HMMEngine.
            trade_memory:  Optional TradeMemory instance.  When provided, position
                           sizes are scaled by regime win rate and ATR multipliers
                           are adjusted per symbol stop-hit rate.
        """
        self.config = config
        self._min_confidence   = float(config.get("min_confidence",      self._DEFAULT_MIN_CONFIDENCE))
        self._rebalance_thresh = float(config.get("rebalance_threshold", self._DEFAULT_REBALANCE_THRESH))
        self._strategy_map: dict[int, BaseStrategy] = {}
        self._current_sizes:  dict[str, float] = {}   # symbol -> last emitted position_size_pct
        self._trade_memory = trade_memory
        self._build_strategy_map(regime_infos)

    # ── Public ─────────────────────────────────────────────────────────────────

    def generate_signals(
        self,
        symbols: list[str],
        bars: dict[str, pd.DataFrame],
        regime_state: RegimeState,
        is_flickering: bool = False,
    ) -> list[Signal]:
        """Generate position targets for all symbols given the current regime.

        Args:
            symbols: Universe of tradeable tickers.
            bars: Per-symbol OHLCV DataFrames (must have ≥ 50 rows each).
            regime_state: Current HMM-filtered regime estimate.
            is_flickering: True when HMMEngine reports rapid state switching.

        Returns:
            List of Signal objects.  Symbols with insufficient data or whose
            target hasn't changed materially are omitted (treat as HOLD).
        """
        strategy = self._strategy_map.get(regime_state.state_id)
        if strategy is None:
            logger.warning(
                "No strategy mapped for regime_id=%d (%s); skipping all signals.",
                regime_state.state_id, regime_state.label,
            )
            return []

        uncertain = regime_state.probability < self._min_confidence or is_flickering

        signals: list[Signal] = []
        for sym in symbols:
            sym_bars = bars.get(sym)
            if sym_bars is None or len(sym_bars) < 50:
                logger.debug("Skipping %s: insufficient bars (%d)", sym, len(sym_bars) if sym_bars is not None else 0)
                continue

            sig = strategy.generate_signal(sym, sym_bars, regime_state)
            if sig is None:
                continue

            # ── Adaptive sizing from trade memory ─────────────────────────────
            if self._trade_memory is not None:
                # 1. Scale size by regime win rate (Bayesian blend)
                regime_scalar = self._trade_memory.regime_size_scalar(
                    regime_state.confirmed_label
                )
                if regime_scalar != 1.0:
                    sig.position_size_pct = round(sig.position_size_pct * regime_scalar, 4)
                    sig.reasoning += f" [mem_scalar={regime_scalar:.2f}]"

                # 2. Widen/tighten stop based on per-symbol stop-hit rate
                atr_mult   = self._trade_memory.atr_mult(sym, default=3.0)
                if atr_mult != 3.0 and sig.entry_price > sig.stop_loss:
                    old_dist       = sig.entry_price - sig.stop_loss
                    new_dist       = old_dist * (atr_mult / 3.0)
                    sig.stop_loss  = round(sig.entry_price - new_dist, 4)
                    sig.reasoning += f" [atr_mult={atr_mult:.1f}]"

            if uncertain:
                sig.position_size_pct = round(sig.position_size_pct * 0.5, 4)
                sig.leverage = 1.0
                sig.reasoning += " [UNCERTAINTY — size halved]"
                sig.metadata["uncertainty"] = True

            # Suppress rebalance when drift is within threshold
            prev = self._current_sizes.get(sym)
            if prev is not None and abs(sig.position_size_pct - prev) < self._rebalance_thresh:
                logger.debug(
                    "Suppressing rebalance for %s: |%.3f - %.3f| = %.3f < %.2f",
                    sym, sig.position_size_pct, prev,
                    abs(sig.position_size_pct - prev), self._rebalance_thresh,
                )
                continue

            self._current_sizes[sym] = sig.position_size_pct
            signals.append(sig)

        return signals

    def update_regime_infos(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """Rebuild the strategy mapping after an HMM retrain."""
        self._build_strategy_map(regime_infos)

    # ── Private ────────────────────────────────────────────────────────────────

    def _build_strategy_map(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """Assign strategies by volatility rank, independent of return-based labels.

        Vol rank position = vol_rank / (n_regimes - 1):
            position <= 0.33  →  LowVolBullStrategy
            position >= 0.67  →  HighVolDefensiveStrategy
            else              →  MidVolCautiousStrategy
        """
        infos = list(regime_infos.values())
        n     = len(infos)
        if n == 0:
            self._strategy_map = {}
            return

        sorted_by_vol = sorted(infos, key=lambda r: r.expected_volatility)

        self._strategy_map = {}
        for vol_rank, info in enumerate(sorted_by_vol):
            position = vol_rank / max(n - 1, 1)   # 0.0 = calmest, 1.0 = most volatile

            if position <= 0.33:
                strategy: BaseStrategy = LowVolBullStrategy()
            elif position >= 0.67:
                strategy = HighVolDefensiveStrategy()
            else:
                strategy = MidVolCautiousStrategy()

            self._strategy_map[info.regime_id] = strategy
            logger.info(
                "  regime_id=%-2d  %-14s  E[vol]=%.3f  vol_rank=%d/%d  pos=%.2f  -> %s",
                info.regime_id, info.regime_name,
                info.expected_volatility, vol_rank, n - 1,
                position, strategy.name,
            )


# ── Label-to-strategy convenience map ─────────────────────────────────────────
# Fallback for code paths that don't have vol-ranked RegimeInfo available.

LABEL_TO_STRATEGY: dict[str, type[BaseStrategy]] = {
    "CRASH":       HighVolDefensiveStrategy,
    "STRONG_BEAR": HighVolDefensiveStrategy,
    "BEAR":        HighVolDefensiveStrategy,
    "WEAK_BEAR":   MidVolCautiousStrategy,
    "NEUTRAL":     MidVolCautiousStrategy,
    "WEAK_BULL":   MidVolCautiousStrategy,
    "BULL":        LowVolBullStrategy,
    "STRONG_BULL": LowVolBullStrategy,
    "EUPHORIA":    LowVolBullStrategy,
}


# ── Backward-compatible class aliases ─────────────────────────────────────────

CrashDefensiveStrategy   = HighVolDefensiveStrategy
BearTrendStrategy        = HighVolDefensiveStrategy
MeanReversionStrategy    = MidVolCautiousStrategy
BullTrendStrategy        = LowVolBullStrategy
EuphoriaCautiousStrategy = LowVolBullStrategy


# ── RegimeStrategies: backward-compatible wrapper ──────────────────────────────

class RegimeStrategies:
    """Legacy class retained for compatibility with signal_generator.py.

    Call ``set_regime_infos()`` before ``compute_targets()``.  New code should
    use StrategyOrchestrator directly.
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self._orchestrator: Optional[StrategyOrchestrator] = None

    def set_regime_infos(self, regime_infos: dict[int, RegimeInfo]) -> None:
        """Initialise (or reinitialise) the underlying orchestrator."""
        self._orchestrator = StrategyOrchestrator(self.config, regime_infos)

    def compute_targets(
        self,
        regime_state: RegimeState,
        symbols: list[str],
        market_data: "pd.DataFrame | dict[str, pd.DataFrame]",
    ) -> list[AllocationTarget]:
        """Compute equal-weighted allocation targets for each symbol.

        Args:
            regime_state: Current regime from HMMEngine.
            symbols: Universe of tradeable tickers.
            market_data: Either a single OHLCV DataFrame (applied to all symbols)
                         or a per-symbol dict.

        Returns:
            List of AllocationTarget, one per symbol that passes data checks.
        """
        if self._orchestrator is None:
            logger.warning(
                "RegimeStrategies.compute_targets: orchestrator not initialised; "
                "call set_regime_infos() first."
            )
            return []

        if isinstance(market_data, pd.DataFrame):
            bars: dict[str, pd.DataFrame] = {sym: market_data for sym in symbols}
        else:
            bars = market_data  # type: ignore[assignment]

        signals = self._orchestrator.generate_signals(
            symbols, bars, regime_state, is_flickering=False
        )
        return [
            AllocationTarget(
                symbol=sig.symbol,
                target_weight=sig.position_size_pct,
                leverage=sig.leverage,
                regime_label=sig.regime_name,
                has_trend=sig.metadata.get("has_trend", True),
            )
            for sig in signals
        ]

    def detect_trend(self, prices: pd.Series) -> bool:
        """True if the latest close is above the 50-period EMA."""
        if len(prices) < 50:
            return False
        ema50 = float(prices.ewm(span=50, adjust=False).mean().iloc[-1])
        return float(prices.iloc[-1]) > ema50
