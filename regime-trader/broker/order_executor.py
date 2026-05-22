"""Order placement, modification, and cancellation."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Optional

from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce, QueryOrderStatus
from alpaca.trading.requests import (
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
    ReplaceOrderRequest,
    StopLossRequest,
    TakeProfitRequest,
)

from .alpaca_client import AlpacaClient

if TYPE_CHECKING:
    from core.regime_strategies import Signal

logger = logging.getLogger(__name__)

_LIMIT_OFFSET = 0.001   # 0.1% above/below current price for limit orders
_FILL_TIMEOUT = 30      # seconds to wait for a limit fill before cancelling


class OrderStatus(Enum):
    PENDING          = auto()
    FILLED           = auto()
    PARTIALLY_FILLED = auto()
    CANCELLED        = auto()
    REJECTED         = auto()


@dataclass
class OrderResult:
    trade_id:         str
    order_id:         str
    symbol:           str
    status:           OrderStatus
    filled_qty:       float
    filled_avg_price: float
    error:            Optional[str] = None


class OrderExecutor:
    """Translates Signals into Alpaca limit/bracket orders.

    All entry orders are LIMIT at ±0.1% of the current price.  If unfilled
    after 30 seconds, the limit is cancelled; callers can opt into a market
    retry.  Bracket orders attach an OCO stop-loss + take-profit at
    submission so risk is defined from the moment of entry.

    Every submitted order receives a unique trade_id stored as the
    client_order_id prefix, linking signal → order → fill.
    """

    def __init__(self, client: AlpacaClient) -> None:
        self.client = client
        # trade_id → {order_id, symbol} for pending orders
        self._pending: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # Primary order interface
    # ------------------------------------------------------------------

    def submit_order(
        self,
        signal: Signal,
        nav: float,
        retry_at_market: bool = False,
    ) -> OrderResult:
        """Submit a limit order; cancel after 30s if unfilled.

        Args:
            signal:          Signal with direction, entry_price, position_size_pct.
            nav:             Current portfolio NAV used for share sizing.
            retry_at_market: If True, submit a market order on limit timeout.
        """
        trade_id = _new_trade_id()
        symbol   = signal.symbol
        side     = OrderSide.BUY if signal.direction == "LONG" else OrderSide.SELL
        qty      = self._size_to_shares(symbol, signal.position_size_pct, nav)

        if qty <= 0:
            return _rejected(trade_id, symbol, "Computed zero shares — position too small for NAV.")

        current_price = self._get_current_price(symbol)
        limit_price   = round(_limit_price(current_price, side), 2)

        # After-hours signals (EOD window runs after 4 PM ET close) must use OPG
        # so orders fill at next morning's open rather than being instantly canceled.
        market_open = self.client.is_market_open()
        tif = TimeInForce.DAY if market_open else TimeInForce.OPG

        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            limit_price=limit_price,
            side=side,
            time_in_force=tif,
            client_order_id=f"{trade_id}-entry",
        )
        try:
            order = self.client._retry(self.client._rest_client.submit_order, req)
        except Exception as exc:
            logger.error("Order submission failed for %s: %s", symbol, exc)
            return _rejected(trade_id, symbol, str(exc))

        order_id = str(order.id)
        self._pending[trade_id] = {"order_id": order_id, "symbol": symbol}
        logger.info(
            "Limit %s %d %s @ %.2f  tif=%s [trade=%s]",
            side.value.upper(), qty, symbol, limit_price, tif.value, trade_id,
        )

        if not market_open:
            # OPG fills at next open via WebSocket trade-update stream — don't block.
            logger.info(
                "OPG order queued for next open: %s %s (order_id=%s)",
                side.value.upper(), symbol, order_id,
            )
            return OrderResult(
                trade_id=trade_id, order_id=order_id, symbol=symbol,
                status=OrderStatus.PENDING, filled_qty=0.0, filled_avg_price=0.0,
            )

        time.sleep(_FILL_TIMEOUT)
        return self._resolve_or_cancel(trade_id, order_id, symbol, qty, retry_at_market, side)

    def submit_bracket_order(self, signal: Signal, nav: float) -> OrderResult:
        """Submit an OCO bracket: limit entry + attached stop-loss + take-profit.

        Uses signal.stop_loss and signal.take_profit.  Returns OrderResult for
        the parent (entry) leg; the stop and take-profit are managed by Alpaca.

        Only supported for LONG direction.
        """
        trade_id = _new_trade_id()
        symbol   = signal.symbol

        if signal.direction != "LONG":
            return _rejected(trade_id, symbol, "Bracket orders only supported for LONG direction.")
        if signal.take_profit is None:
            return _rejected(trade_id, symbol, "signal.take_profit must be set for bracket orders.")

        qty           = self._size_to_shares(symbol, signal.position_size_pct, nav)
        current_price = self._get_current_price(symbol)
        limit_price   = round(current_price * (1 + _LIMIT_OFFSET), 2)

        tif = TimeInForce.DAY if self.client.is_market_open() else TimeInForce.OPG
        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            limit_price=limit_price,
            side=OrderSide.BUY,
            time_in_force=tif,
            order_class=OrderClass.BRACKET,
            stop_loss=StopLossRequest(stop_price=round(signal.stop_loss, 2)),
            take_profit=TakeProfitRequest(limit_price=round(signal.take_profit, 2)),
            client_order_id=f"{trade_id}-bracket",
        )
        try:
            order = self.client._retry(self.client._rest_client.submit_order, req)
        except Exception as exc:
            logger.error("Bracket order failed for %s: %s", symbol, exc)
            return _rejected(trade_id, symbol, str(exc))

        order_id = str(order.id)
        self._pending[trade_id] = {"order_id": order_id, "symbol": symbol}
        logger.info(
            "Bracket BUY %d %s @ %.2f (stop=%.2f tp=%.2f) [trade=%s]",
            qty, symbol, limit_price, signal.stop_loss, signal.take_profit, trade_id,
        )
        return OrderResult(
            trade_id=trade_id, order_id=order_id, symbol=symbol,
            status=OrderStatus.PENDING, filled_qty=0.0, filled_avg_price=0.0,
        )

    def modify_stop(self, symbol: str, new_stop: float) -> bool:
        """Tighten the active stop-loss order for a position.

        Only raises the stop price (for longs); widening is refused.

        Returns:
            True if the stop was successfully tightened.
        """
        req    = GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol], limit=50)
        orders = self.client._retry(self.client._rest_client.get_orders, req)

        stop_order = next(
            (o for o in orders if str(o.type).lower() in ("stop", "stop_limit")),
            None,
        )
        if stop_order is None:
            logger.warning("modify_stop: no active stop order found for %s", symbol)
            return False

        current_stop = float(stop_order.stop_price or 0)
        if new_stop <= current_stop:
            logger.debug(
                "modify_stop: %.2f ≤ current %.2f — refusing to widen for %s",
                new_stop, current_stop, symbol,
            )
            return False

        try:
            self.client._retry(
                self.client._rest_client.replace_order_by_id,
                str(stop_order.id),
                ReplaceOrderRequest(stop_price=round(new_stop, 2)),
            )
            logger.info("Stop tightened for %s: %.2f → %.2f", symbol, current_stop, new_stop)
            return True
        except Exception as exc:
            logger.error("Failed to tighten stop for %s: %s", symbol, exc)
            return False

    # ------------------------------------------------------------------
    # Order management
    # ------------------------------------------------------------------

    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order by ID.  Returns True if accepted."""
        try:
            # Call directly (no retry) — "already filled/cancelled" is not transient
            self.client._rest_client.cancel_order_by_id(order_id)
            logger.info("Cancelled order %s", order_id)
            return True
        except Exception as exc:
            logger.warning("Could not cancel order %s: %s", order_id, exc)
            return False

    def cancel_all_orders(self) -> int:
        """Cancel all open orders.  Returns count cancelled."""
        result = self.client._retry(self.client._rest_client.cancel_orders)
        n = len(result) if result else 0
        logger.info("Cancelled %d open orders.", n)
        return n

    def get_order_status(self, order_id: str) -> OrderResult:
        """Poll current status of an order."""
        try:
            o = self.client._retry(self.client._rest_client.get_order_by_id, order_id)
            return _order_to_result("", o)
        except Exception as exc:
            return OrderResult(
                trade_id="", order_id=order_id, symbol="",
                status=OrderStatus.REJECTED, filled_qty=0.0,
                filled_avg_price=0.0, error=str(exc),
            )

    # ------------------------------------------------------------------
    # Position closing
    # ------------------------------------------------------------------

    def close_position(self, symbol: str) -> OrderResult:
        """Close an open position at market."""
        trade_id = _new_trade_id()
        try:
            order = self.client._retry(self.client._rest_client.close_position, symbol)
            logger.info("Closing position: %s", symbol)
            return OrderResult(
                trade_id=trade_id, order_id=str(order.id), symbol=symbol,
                status=OrderStatus.PENDING, filled_qty=0.0, filled_avg_price=0.0,
            )
        except Exception as exc:
            return _rejected(trade_id, symbol, str(exc))

    def close_all_positions(self) -> list[OrderResult]:
        """Cancel all open orders and close every position at market."""
        self.cancel_all_orders()
        closed  = self.client._retry(
            self.client._rest_client.close_all_positions, cancel_orders=True
        )
        results = []
        for item in (closed or []):
            trade_id = _new_trade_id()
            if getattr(item, "status", None) == 200 and hasattr(item.body, "id"):
                o = item.body
                results.append(OrderResult(
                    trade_id=trade_id, order_id=str(o.id), symbol=o.symbol,
                    status=OrderStatus.PENDING, filled_qty=0.0, filled_avg_price=0.0,
                ))
            else:
                results.append(OrderResult(
                    trade_id=trade_id, order_id="", symbol="",
                    status=OrderStatus.REJECTED, filled_qty=0.0, filled_avg_price=0.0,
                    error=str(getattr(item, "body", item)),
                ))
        logger.info("Closing all positions (%d submitted).", len(results))
        return results

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _size_to_shares(self, symbol: str, position_size_pct: float, nav: float) -> int:
        """Convert NAV fraction to whole share count."""
        price = self._get_current_price(symbol)
        if price <= 0:
            return 0
        return int((nav * position_size_pct) / price)

    def _get_current_price(self, symbol: str) -> float:
        """Fetch latest close price for a symbol."""
        bars = self.client.get_latest_bars([symbol])
        if bars.empty or symbol not in bars.index:
            raise ValueError(f"Cannot get current price for {symbol}")
        return float(bars.loc[symbol, "close"])

    def _resolve_or_cancel(
        self,
        trade_id: str,
        order_id: str,
        symbol: str,
        qty: int,
        retry_at_market: bool,
        side: OrderSide,
    ) -> OrderResult:
        """After the fill timeout: return filled result, or cancel and optionally retry."""
        o          = self.client._retry(self.client._rest_client.get_order_by_id, order_id)
        # OrderStatus is a StrEnum; .value gives the raw string e.g. "filled"
        raw_status = getattr(o.status, "value", str(o.status)).lower()
        filled_qty = float(o.filled_qty or 0)
        fill_price = float(o.filled_avg_price) if o.filled_avg_price else 0.0

        self._pending.pop(trade_id, None)

        if "filled" in raw_status and "partial" not in raw_status:
            return OrderResult(
                trade_id=trade_id, order_id=order_id, symbol=symbol,
                status=OrderStatus.FILLED, filled_qty=filled_qty, filled_avg_price=fill_price,
            )

        # Attempt cancel; if Alpaca rejects because order is already filled, re-read and return
        cancelled = self.cancel_order(order_id)
        if not cancelled:
            o2 = self.client._retry(self.client._rest_client.get_order_by_id, order_id)
            raw2 = getattr(o2.status, "value", str(o2.status)).lower()
            fq2  = float(o2.filled_qty or 0)
            fp2  = float(o2.filled_avg_price) if o2.filled_avg_price else 0.0
            if "filled" in raw2 and "partial" not in raw2:
                return OrderResult(
                    trade_id=trade_id, order_id=order_id, symbol=symbol,
                    status=OrderStatus.FILLED, filled_qty=fq2, filled_avg_price=fp2,
                )

        remaining = qty - int(filled_qty)
        logger.info(
            "Limit %s unfilled after %ds (filled %.0f/%d) — cancelled.",
            order_id, _FILL_TIMEOUT, filled_qty, qty,
        )

        if retry_at_market and remaining > 0:
            return self._market_order(trade_id, symbol, remaining, side)

        return OrderResult(
            trade_id=trade_id, order_id=order_id, symbol=symbol,
            status=OrderStatus.CANCELLED, filled_qty=filled_qty, filled_avg_price=fill_price,
        )

    def _market_order(
        self, trade_id: str, symbol: str, qty: int, side: OrderSide
    ) -> OrderResult:
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            time_in_force=TimeInForce.DAY,
            client_order_id=f"{trade_id}-mkt",
        )
        try:
            order = self.client._retry(self.client._rest_client.submit_order, req)
            logger.info("Market %s %d %s [trade=%s]", side.value.upper(), qty, symbol, trade_id)
            return OrderResult(
                trade_id=trade_id, order_id=str(order.id), symbol=symbol,
                status=OrderStatus.PENDING, filled_qty=0.0, filled_avg_price=0.0,
            )
        except Exception as exc:
            return _rejected(trade_id, symbol, str(exc))


# ------------------------------------------------------------------
# Module-level helpers
# ------------------------------------------------------------------

def _new_trade_id() -> str:
    return uuid.uuid4().hex[:16]


def _limit_price(current_price: float, side: OrderSide) -> float:
    if side == OrderSide.BUY:
        return current_price * (1 + _LIMIT_OFFSET)
    return current_price * (1 - _LIMIT_OFFSET)


def _rejected(trade_id: str, symbol: str, reason: str) -> OrderResult:
    return OrderResult(
        trade_id=trade_id, order_id="", symbol=symbol,
        status=OrderStatus.REJECTED, filled_qty=0.0,
        filled_avg_price=0.0, error=reason,
    )


def _order_to_result(trade_id: str, o) -> OrderResult:
    _STATUS_MAP = {
        "filled":           OrderStatus.FILLED,
        "partially_filled": OrderStatus.PARTIALLY_FILLED,
        "canceled":         OrderStatus.CANCELLED,
        "cancelled":        OrderStatus.CANCELLED,
        "rejected":         OrderStatus.REJECTED,
        "pending_new":      OrderStatus.PENDING,
        "new":              OrderStatus.PENDING,
        "accepted":         OrderStatus.PENDING,
    }
    raw    = getattr(o.status, "value", str(o.status)).lower()
    status = _STATUS_MAP.get(raw, OrderStatus.PENDING)
    return OrderResult(
        trade_id=trade_id,
        order_id=str(o.id),
        symbol=o.symbol,
        status=status,
        filled_qty=float(o.filled_qty or 0),
        filled_avg_price=float(o.filled_avg_price) if o.filled_avg_price else 0.0,
    )
