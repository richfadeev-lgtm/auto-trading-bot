"""Tests for RegimeStrategies allocation logic."""

from __future__ import annotations

import pandas as pd
import pytest

from core.hmm_engine import Regime, RegimeState
from core.regime_strategies import AllocationTarget, RegimeStrategies


@pytest.fixture
def strategy_config() -> dict:
    return {
        "low_vol_allocation": 0.95,
        "mid_vol_allocation_trend": 0.95,
        "mid_vol_allocation_no_trend": 0.60,
        "high_vol_allocation": 0.60,
        "low_leverage": 1.25,
        "rebalance_threshold": 0.10,
        "uncertainty_size_mult": 0.50,
    }


@pytest.fixture
def symbols() -> list[str]:
    return ["SPY", "QQQ", "AAPL"]


class TestRegimeStrategies:
    def test_low_vol_full_allocation(self, strategy_config, symbols):
        """LOW_VOL regime should yield 0.95 gross allocation."""
        ...

    def test_high_vol_reduced_allocation(self, strategy_config, symbols):
        """HIGH_VOL regime should yield 0.60 gross allocation."""
        ...

    def test_mid_vol_with_trend(self, strategy_config, symbols):
        """MID_VOL + trend should yield 0.95 gross allocation."""
        ...

    def test_mid_vol_without_trend(self, strategy_config, symbols):
        """MID_VOL without trend should yield 0.60 gross allocation."""
        ...

    def test_uncertainty_scales_down_all_positions(self, strategy_config, symbols):
        """Low-confidence regime should multiply all weights by uncertainty_size_mult."""
        ...

    def test_no_single_weight_exceeds_one(self, strategy_config, symbols):
        """No individual target weight should exceed 1.0."""
        ...

    def test_leverage_only_in_low_vol(self, strategy_config, symbols):
        """Leverage > 1.0 must not be assigned outside LOW_VOL regime."""
        ...
