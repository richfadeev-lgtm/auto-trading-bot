"""Real-time position and P&L tracking."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import pandas as pd

from .alpaca_client import AlpacaClient

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Live position with extended tracking metadata."""
    symbol:          str
    qty:             float
    avg_entry_price: float
    current_price:   float
    market_value:    float
    unrealized_pnl:  float
    weight:          float                     # market_value / portfolio NAV
    stop_level:      float = 0.0              # current stop-loss price
    entry_time:      Optional[pd.Timestamp] = None
    regime_at_entry: str = ""                 # confirmed label when position opened
    current_regime:  str = ""                 # latest confirmed regime label

    @property
    def holding_period(self) -> Optional[pd.Timedelta]:
        if self.entry_time is None:
            return None
        return pd.Timestamp.now(tz="UTC") - self.entry_time


@dataclass
class PortfolioSnapshot:
    nav:                float
    cash:               float
    positions:          list[Position]
    total_market_value: float
    gross_exposure:     float       # sum(abs(market_value)) / nav
    leverage:           float
    timestamp:          pd.Timestamp


class PositionTracker:
    """Maintains a live view of positions and portfolio-level risk metrics.

    On startup, reconciles internal state with actual Alpaca positions via
    sync().  start_streaming() subscribes to the Alpaca trading WebSocket for
    instant fill notifications.  After every fill, calls
    circuit_breaker.update(equity) if a CircuitBreaker is provided.
    """

    def __init__(
        self,
        client: AlpacaClient,
        circuit_breaker: Optional[object] = None,
    ) -> None:
        self.client           = client
        self._circuit_breaker = circuit_breaker
        self._positions: dict[str, Position] = {}
        self._nav:       float = 0.0
        self._snapshots: list[PortfolioSnapshot] = []
        self._lock       = threading.Lock()
        self._stream     = None
        self._stream_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # REST sync & reconciliation
    # ------------------------------------------------------------------

    def sync(self) -> PortfolioSnapshot:
        """Fetch current state from Alpaca, reconcile, and return a snapshot.

        Positions present in Alpaca but not internally tracked are added
        with unknown entry metadata.  Positions tracked internally but absent
        from Alpaca are treated as externally closed and removed.
        """
        acct = self.client.get_account()
        nav  = float(acct["portfolio_value"])
        cash = float(acct["cash"])

        raw_positions = self.client.get_positions()
        broker_syms   = {p["symbol"] for p in raw_positions}

        with self._lock:
            self._nav = nav
            new_positions: dict[str, Position] = {}

            for p in raw_positions:
                sym      = p["symbol"]
                mv       = float(p["market_value"])
                existing = self._positions.get(sym)
                new_positions[sym] = Position(
                    symbol          = sym,
                    qty             = float(p["qty"]),
                    avg_entry_price = float(p["avg_entry_price"]),
                    current_price   = float(p["current_price"]),
                    market_value    = mv,
                    unrealized_pnl  = float(p["unrealized_pl"]),
                    weight          = mv / nav if nav > 0 else 0.0,
                    stop_level      = existing.stop_level if existing else 0.0,
                    entry_time      = existing.entry_time if existing else None,
                    regime_at_entry = existing.regime_at_entry if existing else "",
                    current_regime  = existing.current_regime if existing else "",
                )

            closed_syms = set(self._positions) - broker_syms
            if closed_syms:
                logger.info("Reconciliation: positions closed externally: %s", closed_syms)

            self._positions = new_positions

        total_mv = sum(p.market_value for p in new_positions.values())
        snap = PortfolioSnapshot(
            nav                = nav,
            cash               = cash,
            positions          = list(new_positions.values()),
            total_market_value = total_mv,
            gross_exposure     = total_mv / nav if nav > 0 else 0.0,
            leverage           = total_mv / cash if cash > 0 else 0.0,
            timestamp          = pd.Timestamp.now(tz="UTC"),
        )
        self._snapshots.append(snap)
        return snap

    # ------------------------------------------------------------------
    # WebSocket streaming
    # ------------------------------------------------------------------

    def start_streaming(self) -> None:
        """Start WebSocket subscription for real-time fill notifications."""
        from alpaca.trading.stream import TradingStream

        self._stream = TradingStream(
            api_key=self.client._api_key,
            secret_key=self.client._secret_key,
            paper=self.client.paper,
        )
        self._stream.subscribe_trade_updates(self._on_trade_update)
        self._stream_thread = threading.Thread(
            target=self._stream.run,
            name="alpaca-trading-stream",
            daemon=True,
        )
        self._stream_thread.start()
        logger.info("Trading stream started.")

    def stop_streaming(self) -> None:
        """Stop the WebSocket trading stream."""
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception as exc:
                logger.warning("Error stopping trading stream: %s", exc)
            self._stream = None
        logger.info("Trading stream stopped.")

    async def _on_trade_update(self, data) -> None:
        """Handle fill / partial-fill events from the Alpaca trading stream."""
        event = str(data.event).lower()
        if event not in ("fill", "partial_fill"):
            return

        order  = data.order
        symbol = order.symbol
        qty    = float(getattr(data, "qty", None) or order.filled_qty or 0)
        price  = float(getattr(data, "price", None) or order.filled_avg_price or 0)
        side   = str(order.side).lower()

        logger.info("Fill: %s %s qty=%.2f @ %.4f", side.upper(), symbol, qty, price)

        with self._lock:
            self._apply_fill_internal(symbol, qty, price, side)

        if self._circuit_breaker is not None:
            try:
                acct   = self.client.get_account()
                equity = float(acct["equity"])
                self._circuit_breaker.update(equity)
            except Exception as exc:
                logger.warning("CircuitBreaker.update() after fill failed: %s", exc)

    # ------------------------------------------------------------------
    # Position accessors
    # ------------------------------------------------------------------

    def get_position(self, symbol: str) -> Optional[Position]:
        """Return cached Position for symbol, or None if not held."""
        with self._lock:
            return self._positions.get(symbol)

    def get_weights(self) -> dict[str, float]:
        """Return {symbol: weight} mapping for all open positions."""
        with self._lock:
            return {sym: p.weight for sym, p in self._positions.items()}

    def get_nav(self) -> float:
        """Return last-synced NAV."""
        return self._nav

    def apply_fill(
        self,
        symbol:       str,
        filled_qty:   float,
        filled_price: float,
        side:         str,
        stop_level:   float = 0.0,
        entry_regime: str   = "",
    ) -> None:
        """Update internal position state immediately after a confirmed fill.

        Args:
            symbol:       Ticker.
            filled_qty:   Absolute share quantity filled.
            filled_price: Average fill price.
            side:         ``"buy"`` or ``"sell"``.
            stop_level:   Stop-loss price for a new long entry.
            entry_regime: Regime label at time of entry.
        """
        with self._lock:
            self._apply_fill_internal(
                symbol, filled_qty, filled_price, side.lower(),
                stop_level=stop_level,
                entry_regime=entry_regime,
            )

    def update_stop(self, symbol: str, new_stop: float) -> None:
        """Record a tightened stop level for an open position."""
        with self._lock:
            if symbol in self._positions:
                self._positions[symbol].stop_level = new_stop

    def update_regime(self, current_regime: str) -> None:
        """Broadcast a new regime label to all tracked positions."""
        with self._lock:
            for p in self._positions.values():
                p.current_regime = current_regime

    def get_history(self) -> pd.DataFrame:
        """Return historical PortfolioSnapshots as a DataFrame."""
        if not self._snapshots:
            return pd.DataFrame()
        rows = [
            {
                "timestamp":          s.timestamp,
                "nav":                s.nav,
                "cash":               s.cash,
                "gross_exposure":     s.gross_exposure,
                "leverage":           s.leverage,
                "total_market_value": s.total_market_value,
                "n_positions":        len(s.positions),
            }
            for s in self._snapshots
        ]
        return pd.DataFrame(rows).set_index("timestamp")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_fill_internal(
        self,
        symbol:       str,
        qty:          float,
        price:        float,
        side:         str,
        stop_level:   float = 0.0,
        entry_regime: str   = "",
    ) -> None:
        """Mutate _positions based on a fill event.  Caller must hold _lock."""
        nav = self._nav

        if side == "buy":
            existing = self._positions.get(symbol)
            if existing is None:
                mv = qty * price
                self._positions[symbol] = Position(
                    symbol          = symbol,
                    qty             = qty,
                    avg_entry_price = price,
                    current_price   = price,
                    market_value    = mv,
                    unrealized_pnl  = 0.0,
                    weight          = mv / nav if nav > 0 else 0.0,
                    stop_level      = stop_level,
                    entry_time      = pd.Timestamp.now(tz="UTC"),
                    regime_at_entry = entry_regime,
                    current_regime  = entry_regime,
                )
            else:
                total_cost           = existing.avg_entry_price * existing.qty + price * qty
                new_qty              = existing.qty + qty
                new_avg              = total_cost / new_qty if new_qty > 0 else price
                mv                   = new_qty * price
                existing.qty             = new_qty
                existing.avg_entry_price = new_avg
                existing.current_price   = price
                existing.market_value    = mv
                existing.unrealized_pnl  = (price - new_avg) * new_qty
                existing.weight          = mv / nav if nav > 0 else 0.0

        elif side == "sell":
            existing = self._positions.get(symbol)
            if existing is None:
                return
            new_qty = existing.qty - qty
            if new_qty <= 1e-6:
                del self._positions[symbol]
                logger.debug("Position closed: %s", symbol)
            else:
                mv                    = new_qty * price
                existing.qty          = new_qty
                existing.current_price = price
                existing.market_value  = mv
                existing.unrealized_pnl = (price - existing.avg_entry_price) * new_qty
                existing.weight        = mv / nav if nav > 0 else 0.0

    def _compute_exposure(self, positions: dict[str, Position], nav: float) -> float:
        """Sum abs(market_value) / nav across all positions."""
        if nav <= 0:
            return 0.0
        return sum(abs(p.market_value) for p in positions.values()) / nav
