"""Structured JSON logging with four rotating per-channel log files."""

from __future__ import annotations

import json
import logging
import logging.handlers
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_MB             = 1_024 * 1_024
_ROTATE_BYTES   = 10 * _MB   # 10 MB per file before rotation
_ROTATE_BACKUPS = 30         # 30 backup files ≈ 30 days at moderate volume

# Attributes present on every LogRecord that should NOT be treated as extra fields
_LOG_RECORD_BUILTIN = frozenset({
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "message", "taskName",
})


class _JsonFormatter(logging.Formatter):
    """Emit one JSON object per log record, including all extra= fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts":     datetime.now(tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level":  record.levelname,
            "logger": record.name,
            "msg":    record.getMessage(),
        }
        # Inject extra= kwargs the caller passed in
        for key, val in record.__dict__.items():
            if key not in _LOG_RECORD_BUILTIN and not key.startswith("_"):
                payload[key] = val
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class _RichConsoleHandler(logging.StreamHandler):
    """Write log lines to stdout using Rich colour-coding."""

    _STYLES: dict[str, str] = {
        "DEBUG":    "dim",
        "INFO":     "cyan",
        "WARNING":  "yellow",
        "ERROR":    "bold red",
        "CRITICAL": "bold red reverse",
    }

    def emit(self, record: logging.LogRecord) -> None:
        try:
            from rich.console import Console
            from rich.text import Text
            ts    = datetime.now(tz=timezone.utc).strftime("%H:%M:%S")
            style = self._STYLES.get(record.levelname, "")
            text  = Text(
                f"[{ts}] [{record.levelname:<8}] {record.name}: {record.getMessage()}",
                style=style,
            )
            Console().print(text)
        except Exception:
            self.handleError(record)


class Logger:
    """Structured JSON rotating logger with four per-channel output files.

    Files written to *log_dir*:
        main.log    — general system events
        trades.log  — order and fill events
        alerts.log  — alert dispatches
        regime.log  — regime changes and HMM events

    Every entry carries shared *context* fields set via :meth:`set_context`
    (regime, probability, equity, daily_pnl, positions).  The console mirror
    uses Rich for colour-coded output.
    """

    def __init__(
        self,
        name: str = "regime-trader",
        log_dir: Optional[Path] = None,
        level: str = "INFO",
    ) -> None:
        self.name    = name
        self.log_dir = Path(log_dir) if log_dir else None
        self._level  = getattr(logging, level.upper(), logging.INFO)
        self._lock   = threading.Lock()
        self._context: dict[str, Any] = {}

        self._main:   Optional[logging.Logger] = None
        self._trades: Optional[logging.Logger] = None
        self._alerts: Optional[logging.Logger] = None
        self._regime: Optional[logging.Logger] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """Create handlers and formatters.  Must be called once before use."""
        self._main   = self._make_logger(f"{self.name}.main",   "main.log",   console=True)
        self._trades = self._make_logger(f"{self.name}.trades", "trades.log", console=False)
        self._alerts = self._make_logger(f"{self.name}.alerts", "alerts.log", console=False)
        self._regime = self._make_logger(f"{self.name}.regime", "regime.log", console=False)

        # Silence noisy third-party loggers
        for noisy in ("alpaca", "urllib3", "hmmlearn", "websocket"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    def _make_logger(
        self,
        name: str,
        filename: str,
        console: bool,
    ) -> logging.Logger:
        lg = logging.getLogger(name)
        lg.handlers.clear()           # prevent duplicate handlers on re-init
        lg.setLevel(self._level)
        lg.propagate = False

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(
                self.log_dir / filename,
                maxBytes    = _ROTATE_BYTES,
                backupCount = _ROTATE_BACKUPS,
                encoding    = "utf-8",
            )
            fh.setFormatter(_JsonFormatter())
            lg.addHandler(fh)

        if console:
            ch = _RichConsoleHandler()
            ch.setLevel(self._level)
            lg.addHandler(ch)

        return lg

    # ------------------------------------------------------------------
    # Shared context (appended to every log entry)
    # ------------------------------------------------------------------

    def set_context(
        self,
        regime: str = "",
        probability: float = 0.0,
        equity: float = 0.0,
        daily_pnl: float = 0.0,
        positions: Optional[list[str]] = None,
    ) -> None:
        """Update fields injected into every subsequent log entry."""
        with self._lock:
            self._context = {
                "regime":      regime,
                "probability": round(probability, 4),
                "equity":      round(equity, 2),
                "daily_pnl":   round(daily_pnl, 2),
                "positions":   positions or [],
            }

    def _ctx(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._context)

    # ------------------------------------------------------------------
    # Channel-specific log methods
    # ------------------------------------------------------------------

    def log_trade(
        self,
        symbol: str,
        action: str,
        qty: float,
        price: float,
        **kwargs: Any,
    ) -> None:
        """Emit a structured trade event to trades.log."""
        if self._trades is None:
            return
        self._trades.info(
            "TRADE",
            extra={
                "symbol": symbol,
                "action": action,
                "qty":    round(qty, 4),
                "price":  round(price, 4),
                **self._ctx(),
                **kwargs,
            },
        )

    def log_regime(
        self,
        regime: str,
        confidence: float,
        n_states: int,
        is_stable: bool,
    ) -> None:
        """Emit a regime detection or transition event to regime.log."""
        if self._regime is None:
            return
        self._regime.info(
            "REGIME",
            extra={
                "regime":     regime,
                "confidence": round(confidence, 4),
                "n_states":   n_states,
                "is_stable":  is_stable,
                **self._ctx(),
            },
        )

    def log_risk(self, event: str, details: dict) -> None:
        """Log a risk breach or circuit-breaker activation to main.log."""
        if self._main is None:
            return
        self._main.warning(
            "RISK_EVENT",
            extra={"event": event, "details": details, **self._ctx()},
        )

    def log_alert(self, severity: str, title: str, body: str) -> None:
        """Write a dispatched alert record to alerts.log."""
        if self._alerts is None:
            return
        self._alerts.info(
            "ALERT",
            extra={
                "severity": severity,
                "title":    title,
                "body":     body,
                **self._ctx(),
            },
        )

    # ------------------------------------------------------------------
    # General-purpose proxies (mirror to main.log)
    # ------------------------------------------------------------------

    def info(self, msg: str, **kwargs: Any) -> None:
        if self._main:
            self._main.info(msg, extra={**self._ctx(), **kwargs})

    def warning(self, msg: str, **kwargs: Any) -> None:
        if self._main:
            self._main.warning(msg, extra={**self._ctx(), **kwargs})

    def error(self, msg: str, **kwargs: Any) -> None:
        if self._main:
            self._main.error(msg, extra={**self._ctx(), **kwargs})

    def debug(self, msg: str, **kwargs: Any) -> None:
        if self._main:
            self._main.debug(msg, extra={**self._ctx(), **kwargs})
