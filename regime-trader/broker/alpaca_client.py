"""Thin wrapper around the Alpaca REST API."""

from __future__ import annotations

import logging
import os
import sys
import time
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import GetOrdersRequest
from alpaca.trading.enums import QueryOrderStatus
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import (
    StockBarsRequest,
    StockLatestBarRequest,
    StockLatestQuoteRequest,
    StockSnapshotRequest,
)
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

load_dotenv()

logger = logging.getLogger(__name__)

_PAPER_URL = "https://paper-api.alpaca.markets"
_LIVE_URL  = "https://api.alpaca.markets"

_TIMEFRAME_MAP: dict[str, TimeFrame] = {
    "1Min":   TimeFrame.Minute,
    "5Min":   TimeFrame(5,  TimeFrameUnit.Minute),
    "15Min":  TimeFrame(15, TimeFrameUnit.Minute),
    "1Hour":  TimeFrame.Hour,
    "1Day":   TimeFrame.Day,
    "1Week":  TimeFrame.Week,
    "1Month": TimeFrame.Month,
}

_MAX_RETRIES = 5
_RETRY_BASE  = 2.0   # seconds; doubles each attempt


def _load_credentials() -> tuple[str, str, bool]:
    api_key    = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")
    paper      = os.environ.get("ALPACA_PAPER", "true").lower() not in ("false", "0", "no")
    if not api_key or not secret_key:
        raise EnvironmentError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set in the .env file."
        )
    return api_key, secret_key, paper


def _confirm_live_trading() -> None:
    print(
        "\n⚠️  LIVE TRADING MODE. "
        "Type 'YES I UNDERSTAND THE RISKS' to confirm: ",
        end="",
        flush=True,
    )
    response = input().strip()
    if response != "YES I UNDERSTAND THE RISKS":
        print("Confirmation not received — aborting.")
        sys.exit(1)


def _parse_position(p) -> dict:
    return {
        "symbol":          p.symbol,
        "qty":             float(p.qty),
        "avg_entry_price": float(p.avg_entry_price),
        "current_price":   float(p.current_price),
        "market_value":    float(p.market_value),
        "cost_basis":      float(p.cost_basis),
        "unrealized_pl":   float(p.unrealized_pl),
        "unrealized_plpc": float(p.unrealized_plpc),
        "side":            str(p.side),
    }


class AlpacaClient:
    """Authenticated Alpaca client with paper/live switching.

    Credentials are loaded exclusively from environment variables (via .env).
    In live-trading mode, requires explicit interactive confirmation before
    connecting.  Transient API failures are retried with exponential back-off.
    """

    def __init__(self) -> None:
        api_key, secret_key, paper = _load_credentials()

        if not paper:
            _confirm_live_trading()

        self.paper       = paper
        self._api_key    = api_key
        self._secret_key = secret_key

        self._rest_client = TradingClient(
            api_key=api_key,
            secret_key=secret_key,
            paper=paper,
        )
        self._data_client = StockHistoricalDataClient(
            api_key=api_key,
            secret_key=secret_key,
        )

        self._health_check()
        logger.info(
            "AlpacaClient ready — %s mode",
            "PAPER" if paper else "LIVE",
        )

    # ------------------------------------------------------------------
    # Account
    # ------------------------------------------------------------------

    def get_account(self) -> dict:
        """Return account details (NAV, buying power, status)."""
        acct = self._retry(self._rest_client.get_account)
        return {
            "id":                 str(acct.id),
            "status":             getattr(acct.status, "value", str(acct.status)),
            "equity":             float(acct.equity),
            "cash":               float(acct.cash),
            "buying_power":       float(acct.buying_power),
            "portfolio_value":    float(acct.portfolio_value),
            "pattern_day_trader": acct.pattern_day_trader,
            "daytrade_count":     int(acct.daytrade_count),
        }

    def get_portfolio_value(self) -> float:
        """Return current net asset value."""
        return float(self._retry(self._rest_client.get_account).portfolio_value)

    def get_available_margin(self) -> float:
        """Return available buying power / margin."""
        return float(self._retry(self._rest_client.get_account).buying_power)

    # ------------------------------------------------------------------
    # Market data (REST)
    # ------------------------------------------------------------------

    def get_bars(
        self,
        symbols: list[str],
        timeframe: str,
        start: str,
        end: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Fetch historical OHLCV bars.

        Returns:
            Multi-index DataFrame (symbol, timestamp) with OHLCV columns.
        """
        tf = _TIMEFRAME_MAP.get(timeframe, TimeFrame.Day)
        req = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=tf,
            start=start,
            end=end,
            limit=limit,
            adjustment="all",
            feed="iex",
        )
        bars = self._retry(self._data_client.get_stock_bars, req)
        df = bars.df
        if df.empty:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        df.index.names = ["symbol", "timestamp"]
        df.columns = df.columns.str.lower()
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns:
                df[col] = float("nan")
        return df[["open", "high", "low", "close", "volume"]]

    def get_latest_bars(self, symbols: list[str]) -> pd.DataFrame:
        """Return the most recent completed bar for each symbol."""
        req = StockLatestBarRequest(symbol_or_symbols=symbols, feed="iex")
        result = self._retry(self._data_client.get_stock_latest_bar, req)
        rows = []
        for sym, bar in result.items():
            rows.append({
                "symbol":    sym,
                "timestamp": bar.timestamp,
                "open":      float(bar.open),
                "high":      float(bar.high),
                "low":       float(bar.low),
                "close":     float(bar.close),
                "volume":    float(bar.volume),
            })
        if not rows:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        return pd.DataFrame(rows).set_index("symbol")

    def get_latest_quote(self, symbols: list[str]) -> pd.DataFrame:
        """Return latest NBBO quotes for spread checks."""
        req = StockLatestQuoteRequest(symbol_or_symbols=symbols, feed="iex")
        result = self._retry(self._data_client.get_stock_latest_quote, req)
        rows = []
        for sym, q in result.items():
            rows.append({
                "symbol":    sym,
                "timestamp": q.timestamp,
                "bid_price": float(q.bid_price),
                "ask_price": float(q.ask_price),
                "bid_size":  float(q.bid_size),
                "ask_size":  float(q.ask_size),
            })
        if not rows:
            return pd.DataFrame(columns=["timestamp", "bid_price", "ask_price", "bid_size", "ask_size"])
        return pd.DataFrame(rows).set_index("symbol")

    def get_snapshot(self, symbols: list[str]) -> dict:
        """Return full snapshot (latest bar + quote + daily stats) per symbol."""
        req = StockSnapshotRequest(symbol_or_symbols=symbols, feed="iex")
        result = self._retry(self._data_client.get_stock_snapshot, req)
        out: dict = {}
        for sym, snap in result.items():
            out[sym] = {
                "latest_trade_price": (
                    float(snap.latest_trade.price) if snap.latest_trade else None
                ),
                "latest_bar":     snap.latest_bar,
                "latest_quote":   snap.latest_quote,
                "minute_bar":     snap.minute_bar,
                "daily_bar":      snap.daily_bar,
                "prev_daily_bar": snap.previous_daily_bar,
            }
        return out

    # ------------------------------------------------------------------
    # Positions
    # ------------------------------------------------------------------

    def get_positions(self) -> list[dict]:
        """Return all open positions."""
        raw = self._retry(self._rest_client.get_all_positions)
        return [_parse_position(p) for p in raw]

    def get_position(self, symbol: str) -> Optional[dict]:
        """Return open position for a single symbol, or None if flat."""
        try:
            return _parse_position(
                self._retry(self._rest_client.get_open_position, symbol)
            )
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Orders
    # ------------------------------------------------------------------

    def get_order_history(
        self,
        status: str = "all",
        limit: int = 100,
    ) -> list[dict]:
        """Return recent order history."""
        req = GetOrdersRequest(status=QueryOrderStatus(status), limit=limit)
        orders = self._retry(self._rest_client.get_orders, req)
        return [
            {
                "id":               str(o.id),
                "client_order_id":  str(o.client_order_id),
                "symbol":           o.symbol,
                "qty":              float(o.qty or 0),
                "filled_qty":       float(o.filled_qty or 0),
                "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else None,
                "status":           str(o.status),
                "side":             str(o.side),
                "type":             str(o.type),
                "time_in_force":    str(o.time_in_force),
                "submitted_at":     o.submitted_at,
                "filled_at":        o.filled_at,
            }
            for o in orders
        ]

    # ------------------------------------------------------------------
    # Clock / calendar
    # ------------------------------------------------------------------

    def is_market_open(self) -> bool:
        """Return True if the US equity market is currently open."""
        return self._retry(self._rest_client.get_clock).is_open

    def get_clock(self) -> dict:
        """Return market clock: is_open, next_open, next_close."""
        clock = self._retry(self._rest_client.get_clock)
        return {
            "is_open":    clock.is_open,
            "timestamp":  clock.timestamp,
            "next_open":  clock.next_open,
            "next_close": clock.next_close,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _retry(self, fn, *args, **kwargs):
        """Call fn(*args, **kwargs) with exponential back-off on transient errors."""
        delay = _RETRY_BASE
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt == _MAX_RETRIES:
                    raise
                name = getattr(fn, "__name__", str(fn))
                logger.warning(
                    "API call %s failed (attempt %d/%d): %s — retrying in %.1fs",
                    name, attempt, _MAX_RETRIES, exc, delay,
                )
                time.sleep(delay)
                delay *= 2.0

    def _health_check(self) -> None:
        acct   = self._retry(self._rest_client.get_account)
        # AccountStatus is a StrEnum; .value gives the raw string "ACTIVE"
        status = getattr(acct.status, "value", str(acct.status)).upper()
        if "ACTIVE" not in status:
            raise RuntimeError(
                f"Alpaca account is not ACTIVE (status={status!r}). "
                "Verify credentials and account standing."
            )
        logger.info("Health check passed — account status: %s", status)
