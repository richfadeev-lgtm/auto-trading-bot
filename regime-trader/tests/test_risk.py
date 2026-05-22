"""Tests for RiskManager: position limits, drawdown circuit breakers."""

from __future__ import annotations

import pytest

from core.risk_manager import RiskBreach, RiskCheck, RiskManager
from core.hmm_engine import Regime
from core.regime_strategies import AllocationTarget


@pytest.fixture
def risk_config() -> dict:
    return {
        "max_risk_per_trade": 0.01,
        "max_exposure": 0.80,
        "max_leverage": 1.25,
        "max_single_position": 0.15,
        "max_concurrent": 5,
        "max_daily_trades": 20,
        "daily_dd_reduce": 0.02,
        "daily_dd_halt": 0.03,
        "weekly_dd_reduce": 0.05,
        "weekly_dd_halt": 0.07,
        "max_dd_from_peak": 0.10,
    }


@pytest.fixture
def risk_manager(risk_config) -> RiskManager:
    return RiskManager(config=risk_config, initial_capital=100_000)


class TestRiskManager:
    def test_order_approved_under_all_limits(self, risk_manager):
        """A small new position should pass all checks cleanly."""
        ...

    def test_rejects_when_max_concurrent_reached(self, risk_manager):
        """check_order should reject when max_concurrent positions are already open."""
        ...

    def test_rejects_when_single_position_limit_breached(self, risk_manager):
        """A position exceeding max_single_position should be rejected."""
        ...

    def test_rejects_when_exposure_exceeded(self, risk_manager):
        """Total exposure above max_exposure should block new orders."""
        ...

    def test_daily_dd_reduce_triggers_at_threshold(self, risk_manager):
        """update_nav should return REDUCE_SIZE at daily_dd_reduce."""
        ...

    def test_daily_dd_halt_triggers_at_threshold(self, risk_manager):
        """update_nav should return HALT at daily_dd_halt."""
        ...

    def test_weekly_dd_halt_triggers(self, risk_manager):
        """Weekly drawdown breach should trigger HALT."""
        ...

    def test_peak_dd_halt_triggers(self, risk_manager):
        """Drawdown from all-time peak beyond max_dd_from_peak should trigger HALT."""
        ...

    def test_daily_reset_clears_trade_count(self, risk_manager):
        """reset_daily should zero the daily trade counter."""
        ...

    def test_halt_blocks_all_orders(self, risk_manager):
        """With halt_active, every check_order call should return approved=False."""
        ...
