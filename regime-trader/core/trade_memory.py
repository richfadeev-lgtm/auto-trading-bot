"""Persistent trade outcome memory for adaptive position sizing and exit rules."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_MEMORY_PATH = Path("trade_memory.json")
_PRIOR_TRADES = 10   # pseudo-observations that anchor the Bayesian prior at 50% win rate


@dataclass
class TradeMemo:
    trade_id:    str
    symbol:      str
    regime:      str
    entry_price: float
    size_pct:    float
    entry_ts:    str
    exit_price:  Optional[float] = None
    exit_ts:     Optional[str]   = None
    exit_reason: Optional[str]   = None  # "stop" | "regime_exit" | "signal" | "reconcile"
    pnl_pct:     Optional[float] = None  # (exit - entry) / entry


class TradeMemory:
    """JSON-backed log of every entry and exit.

    Loaded on startup from trade_memory.json.  After each fill the record is
    updated and persisted.  The orchestrator queries this memory every EOD
    cycle to scale position sizes up/down based on regime win rates, and to
    widen/tighten ATR stop multipliers based on per-symbol stop-hit rates.

    Bayesian size scalar
    --------------------
    Win-rate prior: 50% over _PRIOR_TRADES pseudo-trades.
    Observed win rate blended in as real trades accumulate.
    Scalar maps [0%, 100%] win rate → [0.50, 1.30] size multiplier.
    With 0 real trades the scalar is 1.0 (no adjustment).
    With 10 trades at 60% win rate the scalar is ≈ 1.08.
    """

    def __init__(self, path: Path = _MEMORY_PATH) -> None:
        self.path = path
        self._trades: dict[str, TradeMemo] = {}
        self._load()

    # ── Recording ─────────────────────────────────────────────────────────────

    def record_entry(
        self,
        trade_id:    str,
        symbol:      str,
        regime:      str,
        entry_price: float,
        size_pct:    float,
    ) -> None:
        self._trades[trade_id] = TradeMemo(
            trade_id=trade_id, symbol=symbol, regime=regime,
            entry_price=entry_price, size_pct=size_pct,
            entry_ts=datetime.now(tz=timezone.utc).isoformat(),
        )
        self._save()
        logger.debug("TradeMemory entry: %s %s @ %.2f (regime=%s)", symbol, trade_id[:8], entry_price, regime)

    def record_exit(
        self,
        trade_id:   str,
        exit_price: float,
        exit_reason: str = "signal",
    ) -> None:
        rec = self._trades.get(trade_id)
        if rec is None or rec.exit_price is not None:
            return
        rec.exit_price  = exit_price
        rec.exit_ts     = datetime.now(tz=timezone.utc).isoformat()
        rec.exit_reason = exit_reason
        rec.pnl_pct     = (exit_price - rec.entry_price) / rec.entry_price if rec.entry_price else 0.0
        self._save()
        logger.info(
            "TradeMemory exit: %s @ %.2f  pnl=%.2f%%  reason=%s",
            rec.symbol, exit_price, (rec.pnl_pct or 0) * 100, exit_reason,
        )

    def reconcile_exits(
        self,
        open_symbols: set[str],
        price_map:    dict[str, float],
    ) -> None:
        """Catch stop-loss exits the live loop didn't record.

        Called at EOD: any open trade whose symbol is no longer in the
        portfolio was closed by a broker-side stop.  We mark it "stop" and
        record the last known price.
        """
        changed = False
        for rec in self._trades.values():
            if rec.exit_price is not None:
                continue
            if rec.symbol not in open_symbols:
                px = price_map.get(rec.symbol, rec.entry_price)
                rec.exit_price  = px
                rec.exit_ts     = datetime.now(tz=timezone.utc).isoformat()
                rec.exit_reason = "stop"
                rec.pnl_pct     = (px - rec.entry_price) / rec.entry_price if rec.entry_price else 0.0
                changed = True
                logger.info(
                    "TradeMemory reconcile (stop): %s @ %.2f  pnl=%.2f%%",
                    rec.symbol, px, (rec.pnl_pct or 0) * 100,
                )
        if changed:
            self._save()

    # ── Adaptive queries ──────────────────────────────────────────────────────

    def regime_size_scalar(self, regime: str) -> float:
        """Position-size multiplier in [0.50, 1.30] derived from regime win rate.

        Returns 1.0 (no adjustment) when fewer than 3 closed trades exist for
        the regime — avoids reacting to noise from a tiny sample.
        """
        closed = [
            t for t in self._trades.values()
            if t.regime == regime and t.pnl_pct is not None
        ]
        n = len(closed)
        if n < 3:
            return 1.0

        wins = sum(1 for t in closed if (t.pnl_pct or 0) > 0)
        observed_wr = wins / n
        blended_wr  = (_PRIOR_TRADES * 0.5 + n * observed_wr) / (_PRIOR_TRADES + n)
        scalar = 0.50 + blended_wr * 0.80   # [0,1] → [0.50, 1.30]
        result = round(min(max(scalar, 0.50), 1.30), 3)

        logger.debug(
            "TradeMemory scalar: regime=%s  n=%d  wr=%.0f%%  scalar=%.3f",
            regime, n, observed_wr * 100, result,
        )
        return result

    def atr_mult(self, symbol: str, default: float = 3.0) -> float:
        """ATR stop-loss multiplier, adapted by per-symbol stop-hit rate.

        Requires ≥ 5 closed trades for the symbol before adjusting.
        stop_hit_rate > 40%  → widen  (stops too tight, getting whipsawed)
        stop_hit_rate < 10%  → tighten (stops rarely needed, capture more upside)
        """
        closed = [
            t for t in self._trades.values()
            if t.symbol == symbol and t.exit_reason is not None
        ]
        if len(closed) < 5:
            return default
        stop_hits = sum(1 for t in closed if t.exit_reason == "stop")
        rate = stop_hits / len(closed)
        if rate > 0.40:
            return round(min(default + 0.5, 4.5), 1)
        if rate < 0.10:
            return round(max(default - 0.5, 2.0), 1)
        return default

    def open_trade_id(self, symbol: str) -> Optional[str]:
        """Return the most recent open trade_id for a symbol, or None."""
        candidates = [
            t for t in self._trades.values()
            if t.symbol == symbol and t.exit_price is None
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda t: t.entry_ts).trade_id

    def summary(self) -> dict:
        closed = [t for t in self._trades.values() if t.pnl_pct is not None]
        open_  = [t for t in self._trades.values() if t.pnl_pct is None]
        regime_scalars = {
            r: self.regime_size_scalar(r)
            for r in {t.regime for t in closed}
        }
        return {
            "total_trades":   len(self._trades),
            "closed_trades":  len(closed),
            "open_trades":    len(open_),
            "win_rate":       (
                sum(1 for t in closed if (t.pnl_pct or 0) > 0) / len(closed)
                if closed else 0.0
            ),
            "avg_pnl_pct":    (
                sum(t.pnl_pct or 0 for t in closed) / len(closed) * 100
                if closed else 0.0
            ),
            "regime_scalars": regime_scalars,
        }

    # ── Persistence ───────────────────────────────────────────────────────────

    def _load(self) -> None:
        if not self.path.exists():
            logger.info("TradeMemory: no prior file at %s — starting fresh.", self.path)
            return
        try:
            raw = json.loads(self.path.read_text())
            self._trades = {k: TradeMemo(**v) for k, v in raw.items()}
            logger.info("TradeMemory: loaded %d records from %s.", len(self._trades), self.path)
        except Exception as exc:
            logger.warning("TradeMemory: could not load %s: %s — starting fresh.", self.path, exc)

    def _save(self) -> None:
        try:
            self.path.write_text(json.dumps(
                {k: asdict(v) for k, v in self._trades.items()}, indent=2
            ))
        except Exception as exc:
            logger.warning("TradeMemory: save failed: %s", exc)
