"""Real-time and historical market data fetching."""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

import pandas as pd

from broker.alpaca_client import AlpacaClient

logger = logging.getLogger(__name__)

_OHLCV = ["open", "high", "low", "close", "volume"]


class MarketData:
    """Fetches, caches, and serves OHLCV data for the trading universe.

    Maintains a rolling in-memory bar cache so that feature engineering
    always has enough history without redundant API calls.

    Gap handling: weekends and market holidays produce missing rows in
    daily bar data.  load_history() forward-fills price across business-day
    gaps and sets volume to zero for synthetic days, so downstream feature
    code always receives a contiguous index.
    """

    def __init__(self, client: AlpacaClient, config: dict) -> None:
        self.client      = client
        self.config      = config
        self._symbols:   list[str] = config.get("symbols", [])
        self._timeframe: str       = config.get("timeframe", "1Day")
        self._bar_cache: dict[str, pd.DataFrame] = {}
        self._data_stream  = None
        self._stream_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Historical / REST
    # ------------------------------------------------------------------

    def load_history(
        self,
        symbols: Optional[list[str]] = None,
        n_bars: int = 504,
    ) -> dict[str, pd.DataFrame]:
        """Fetch historical bars and populate internal cache.

        Args:
            symbols: Symbols to load; defaults to config universe.
            n_bars:  Number of bars to keep per symbol after gap-filling.

        Returns:
            Mapping of symbol → OHLCV DataFrame sorted by ascending timestamp.
        """
        syms  = symbols or self._symbols
        # Buffer request to ensure n_bars after gap-filling
        start = (
            pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=int(n_bars * 1.6))
        ).isoformat()
        end   = pd.Timestamp.now(tz="UTC").isoformat()

        raw = self.client.get_bars(syms, self._timeframe, start=start, end=end)
        if raw.empty:
            logger.warning("load_history: no data returned for %s", syms)
            return {}

        result: dict[str, pd.DataFrame] = {}
        for sym in syms:
            try:
                df = raw.xs(sym, level="symbol").copy()
            except KeyError:
                logger.warning("No history available for %s — skipping.", sym)
                continue
            df = df.sort_index()
            df = self._fill_gaps(df)
            df = df.tail(n_bars)
            self._validate(df, sym)
            result[sym] = df

        result = self._align_timestamps(result)
        self._bar_cache.update(result)
        return result

    def get_historical_bars(
        self,
        symbol:    str,
        timeframe: str,
        start:     str,
        end:       Optional[str] = None,
    ) -> pd.DataFrame:
        """Fetch historical bars for a single symbol directly from the API."""
        raw = self.client.get_bars([symbol], timeframe, start=start, end=end)
        if raw.empty:
            return pd.DataFrame(columns=_OHLCV)
        try:
            df = raw.xs(symbol, level="symbol").copy()
        except KeyError:
            return pd.DataFrame(columns=_OHLCV)
        return self._fill_gaps(df.sort_index())

    def update(self, symbols: Optional[list[str]] = None) -> dict[str, pd.DataFrame]:
        """Append the latest bar to the cache for each symbol.

        Returns:
            Updated cache snapshot for the requested symbols.
        """
        syms = symbols or self._symbols
        bars = self.client.get_latest_bars(syms)

        for sym in syms:
            if sym not in bars.index:
                continue
            row = bars.loc[sym]
            ts  = row.get("timestamp", pd.Timestamp.now(tz="UTC"))
            new_row = pd.DataFrame(
                [[row["open"], row["high"], row["low"], row["close"], row["volume"]]],
                index=[ts],
                columns=_OHLCV,
            )
            if sym in self._bar_cache:
                if ts not in self._bar_cache[sym].index:
                    self._bar_cache[sym] = (
                        pd.concat([self._bar_cache[sym], new_row]).sort_index()
                    )
            else:
                self._bar_cache[sym] = new_row

        return {s: self._bar_cache[s] for s in syms if s in self._bar_cache}

    def get_bars(self, symbol: str, n_bars: Optional[int] = None) -> pd.DataFrame:
        """Return cached bars for a symbol.

        Args:
            symbol: Ticker.
            n_bars: Tail window; None returns full cache.
        """
        df = self._bar_cache.get(symbol, pd.DataFrame(columns=_OHLCV))
        return df.tail(n_bars) if n_bars else df

    def get_multi(
        self,
        symbols: Optional[list[str]] = None,
        n_bars: Optional[int] = None,
    ) -> dict[str, pd.DataFrame]:
        """Return cached bars for multiple symbols."""
        syms = symbols or self._symbols
        return {s: self.get_bars(s, n_bars) for s in syms if s in self._bar_cache}

    def get_latest_bar(self, symbol: str) -> Optional[pd.Series]:
        """Return most recent cached bar for a symbol, or None if uncached."""
        df = self._bar_cache.get(symbol)
        if df is None or df.empty:
            return None
        return df.iloc[-1]

    def get_latest_quote(self, symbols: Optional[list[str]] = None) -> pd.DataFrame:
        """Fetch current NBBO bid/ask quotes from Alpaca REST."""
        return self.client.get_latest_quote(symbols or self._symbols)

    def get_snapshot(self, symbols: Optional[list[str]] = None) -> dict:
        """Return full snapshot (latest bar + quote + daily stats) per symbol."""
        return self.client.get_snapshot(symbols or self._symbols)

    # ------------------------------------------------------------------
    # WebSocket subscriptions
    # ------------------------------------------------------------------

    def subscribe_bars(
        self,
        symbols:   list[str],
        timeframe: str,
        callback:  Callable,
    ) -> None:
        """Subscribe to real-time bar updates via WebSocket.

        Calls callback(bar) for each update where bar has:
        symbol, open, high, low, close, volume, timestamp.

        Note: Alpaca's real-time bar stream provides 1-minute bars; for
        higher timeframes, prefer scheduled calls to update() instead.

        Args:
            symbols:   Symbols to subscribe.
            timeframe: Resolution hint (informational; Alpaca streams 1-min bars).
            callback:  Synchronous callable invoked on each bar.
        """
        from alpaca.data.live import StockDataStream

        if self._data_stream is not None:
            logger.warning("subscribe_bars: stopping existing data stream first.")
            self.stop_streaming()

        stream = StockDataStream(
            api_key=self.client._api_key,
            secret_key=self.client._secret_key,
        )

        async def _bar_handler(bar):
            try:
                callback(bar)
            except Exception as exc:
                logger.error("Bar callback raised for %s: %s", bar.symbol, exc)

        stream.subscribe_bars(_bar_handler, *symbols)
        self._data_stream   = stream
        self._stream_thread = threading.Thread(
            target=stream.run,
            name="alpaca-data-stream",
            daemon=True,
        )
        self._stream_thread.start()
        logger.info("Subscribed to bars for: %s", symbols)

    def subscribe_quotes(
        self,
        symbols:  list[str],
        callback: Callable,
    ) -> None:
        """Subscribe to real-time NBBO quote updates via WebSocket.

        Calls callback(quote) for each update where quote has:
        symbol, bid_price, ask_price, bid_size, ask_size, timestamp.

        Used for live spread checks before order submission.
        """
        from alpaca.data.live import StockDataStream

        if self._data_stream is not None:
            logger.warning("subscribe_quotes: stopping existing data stream first.")
            self.stop_streaming()

        stream = StockDataStream(
            api_key=self.client._api_key,
            secret_key=self.client._secret_key,
        )

        async def _quote_handler(quote):
            try:
                callback(quote)
            except Exception as exc:
                logger.error("Quote callback raised for %s: %s", quote.symbol, exc)

        stream.subscribe_quotes(_quote_handler, *symbols)
        self._data_stream   = stream
        self._stream_thread = threading.Thread(
            target=stream.run,
            name="alpaca-quote-stream",
            daemon=True,
        )
        self._stream_thread.start()
        logger.info("Subscribed to quotes for: %s", symbols)

    def stop_streaming(self) -> None:
        """Stop any active WebSocket data subscription."""
        if self._data_stream is not None:
            try:
                self._data_stream.stop()
            except Exception as exc:
                logger.warning("Error stopping data stream: %s", exc)
            self._data_stream = None
        logger.info("Data stream stopped.")

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _fill_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill missing business days (weekends, holidays, halts).

        Only applied to daily-bar data.  Price columns are forward-filled from
        the last known bar; volume is set to zero for synthetic gap days so
        downstream volume-based features can detect the absence of trading.
        """
        if df.empty or self._timeframe != "1Day":
            return df
        full_idx = pd.date_range(df.index.min(), df.index.max(), freq="B")
        df = df.reindex(full_idx)
        for col in ["open", "high", "low", "close"]:
            if col in df.columns:
                df[col] = df[col].ffill()
        if "volume" in df.columns:
            df["volume"] = df["volume"].fillna(0.0)
        return df

    def _align_timestamps(
        self, data: dict[str, pd.DataFrame]
    ) -> dict[str, pd.DataFrame]:
        """Intersect all symbol indexes so every symbol shares the same dates."""
        if not data:
            return data
        common_idx = None
        for df in data.values():
            common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
        if common_idx is None or common_idx.empty:
            return data
        return {sym: df.loc[common_idx] for sym, df in data.items()}

    def _validate(self, df: pd.DataFrame, symbol: str) -> None:
        """Raise ValueError if df is missing OHLCV columns or has all-NaN prices."""
        for col in _OHLCV:
            if col not in df.columns:
                raise ValueError(f"{symbol}: missing column '{col}'")
        price_cols = ["open", "high", "low", "close"]
        if df[price_cols].isna().all().any():
            raise ValueError(f"{symbol}: all-NaN price column after gap fill.")
