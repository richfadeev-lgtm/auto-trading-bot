"""Combines HMM regime and strategy logic into actionable trade signals."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import pandas as pd

from .hmm_engine import HMMEngine, RegimeState
from .regime_strategies import AllocationTarget, RegimeStrategies
from .risk_manager import RiskCheck, RiskManager


class SignalAction(Enum):
    BUY = auto()
    SELL = auto()
    REBALANCE = auto()
    HOLD = auto()
    HALT = auto()


@dataclass
class TradeSignal:
    symbol: str
    action: SignalAction
    target_weight: float
    current_weight: float
    regime_state: RegimeState
    risk_check: RiskCheck
    reason: str


class SignalGenerator:
    """Orchestrates the full signal pipeline: features → regime → allocation → risk.

    Workflow per bar:
    1. Receive latest features from FeatureEngineering.
    2. Decode current regime via HMMEngine.
    3. Compute target allocations via RegimeStrategies.
    4. Validate each target via RiskManager.
    5. Compare targets to current holdings; emit signals where drift exceeds threshold.
    """

    def __init__(
        self,
        hmm_engine: HMMEngine,
        strategies: RegimeStrategies,
        risk_manager: RiskManager,
        strategy_config: dict,
    ) -> None:
        """
        Args:
            hmm_engine: Fitted HMMEngine instance.
            strategies: RegimeStrategies instance.
            risk_manager: RiskManager instance.
            strategy_config: The ``strategy`` section of settings.yaml
                             (used for rebalance_threshold).
        """
        self.hmm_engine = hmm_engine
        self.strategies = strategies
        self.risk_manager = risk_manager
        self.strategy_config = strategy_config

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def generate(
        self,
        features: pd.DataFrame,
        market_data: pd.DataFrame,
        current_positions: dict[str, float],
        symbols: list[str],
        nav: float,
    ) -> list[TradeSignal]:
        """Run the full pipeline and return signals for the current bar.

        Args:
            features: Engineered feature DataFrame (latest window).
            market_data: OHLCV data for trend detection.
            current_positions: {symbol: current_weight} snapshot.
            symbols: Active trading universe.
            nav: Current net asset value.

        Returns:
            List of TradeSignal; empty list means no action required.
        """
        ...

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _needs_rebalance(
        self, current_weight: float, target_weight: float
    ) -> bool:
        """Return True if drift exceeds rebalance_threshold."""
        ...

    def _build_signal(
        self,
        symbol: str,
        target: AllocationTarget,
        current_weight: float,
        regime_state: RegimeState,
        risk_check: RiskCheck,
    ) -> Optional[TradeSignal]:
        """Construct a TradeSignal or None if no action is warranted."""
        ...
