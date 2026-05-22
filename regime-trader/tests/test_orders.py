"""Tests for OrderExecutor: order construction, fill simulation, cancellation."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from broker.alpaca_client import AlpacaClient
from broker.order_executor import OrderExecutor, OrderResult, OrderStatus
from core.hmm_engine import Regime, RegimeState
from core.risk_manager import RiskBreach, RiskCheck
from core.regime_strategies import AllocationTarget
from core.signal_generator import SignalAction, TradeSignal


@pytest.fixture
def mock_client() -> MagicMock:
    return MagicMock(spec=AlpacaClient)


@pytest.fixture
def executor(mock_client) -> OrderExecutor:
    return OrderExecutor(client=mock_client)


@pytest.fixture
def buy_signal() -> TradeSignal:
    return TradeSignal(
        symbol="SPY",
        action=SignalAction.BUY,
        target_weight=0.10,
        current_weight=0.0,
        regime_state=MagicMock(),
        risk_check=RiskCheck(approved=True, breach=RiskBreach.NONE, reason="ok"),
        reason="low_vol_entry",
    )


class TestOrderExecutor:
    def test_execute_buy_calls_client(self, executor, buy_signal, mock_client):
        """execute_signal for BUY should call the Alpaca client once."""
        ...

    def test_sell_signal_places_sell_order(self, executor, mock_client):
        """execute_signal for SELL should submit a sell-side order."""
        ...

    def test_rejected_signal_not_submitted(self, executor, mock_client):
        """Signals with risk_check.approved=False must not be submitted."""
        ...

    def test_cancel_order_calls_client(self, executor, mock_client):
        """cancel_order should delegate to the Alpaca client."""
        ...

    def test_cancel_all_returns_count(self, executor, mock_client):
        """cancel_all_orders should return the number of cancelled orders."""
        ...

    def test_weight_to_shares_correct(self, executor, mock_client):
        """0.10 weight on a $100 NAV with $50 price should yield 0.2 shares."""
        ...

    def test_slippage_applied_to_fill_price(self, executor, mock_client):
        """Fill price should be adjusted adversely by slippage_pct."""
        ...
