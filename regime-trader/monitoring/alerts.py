"""Alert notifications for risk events and regime transitions."""

from __future__ import annotations

import smtplib
import ssl
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from enum import Enum
from typing import Optional

from rich.console import Console


class AlertSeverity(Enum):
    INFO     = "INFO"
    WARNING  = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class Alert:
    severity:   AlertSeverity
    title:      str
    body:       str
    timestamp:  datetime
    dedupe_key: str     # rate-limiting key; same key suppressed within window


_STYLES: dict[str, str] = {
    "INFO":     "cyan",
    "WARNING":  "yellow",
    "CRITICAL": "bold red",
}
_ICONS: dict[str, str] = {
    "INFO":     "ℹ️ ",
    "WARNING":  "⚠️  ",
    "CRITICAL": "🛑 ",
}


class AlertManager:
    """Dispatches alerts with per-event-type rate limiting.

    Delivery channels:
        - Console  (always active, Rich-styled)
        - Log file (when a :class:`monitoring.Logger` is injected)
        - Email    (optional; pass ``email_config`` dict)
        - Webhook  (optional; pass ``webhook_url`` string)

    Rate limiting: an alert with a given ``dedupe_key`` is suppressed if
    the same key fired within the last ``rate_limit_minutes``.

    email_config keys: smtp_host, smtp_port (default 465), user, password, to
    """

    def __init__(
        self,
        rate_limit_minutes: int = 15,
        email_config: Optional[dict] = None,
        webhook_url: Optional[str] = None,
        logger: Optional[object] = None,
    ) -> None:
        self.rate_limit_minutes = rate_limit_minutes
        self._last_sent: dict[str, datetime] = {}
        self._console   = Console()
        self._email_cfg = email_config
        self._webhook   = webhook_url
        self._logger    = logger   # monitoring.Logger instance

    # ------------------------------------------------------------------
    # Core dispatch
    # ------------------------------------------------------------------

    def send(self, alert: Alert) -> bool:
        """Dispatch *alert* if it passes rate limiting.

        Returns:
            True if the alert was sent; False if suppressed.
        """
        if self._is_rate_limited(alert.dedupe_key):
            return False
        self._last_sent[alert.dedupe_key] = alert.timestamp
        self._dispatch_console(alert)
        if self._logger is not None:
            self._logger.log_alert(alert.severity.value, alert.title, alert.body)
        if self._email_cfg:
            self._dispatch_email(alert)
        if self._webhook:
            self._dispatch_webhook(alert)
        return True

    # ------------------------------------------------------------------
    # Pre-built trigger constructors
    # ------------------------------------------------------------------

    def regime_change(
        self,
        old_regime: str,
        new_regime: str,
        confidence: float,
    ) -> None:
        """INFO alert on confirmed regime transition."""
        self.send(Alert(
            severity   = AlertSeverity.INFO,
            title      = f"Regime Change: {old_regime} → {new_regime}",
            body       = f"New regime confirmed: {new_regime} ({confidence*100:.1f}% confidence)",
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = f"regime_change:{old_regime}:{new_regime}",
        ))

    def circuit_breaker(
        self,
        status: str,
        details: str,
        severity: AlertSeverity = AlertSeverity.WARNING,
    ) -> None:
        """CRITICAL alert on halt; WARNING on reduce."""
        if "HALT" in status:
            severity = AlertSeverity.CRITICAL
        self.send(Alert(
            severity   = severity,
            title      = f"Circuit Breaker: {status}",
            body       = details,
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = f"circuit_breaker:{status}",
        ))

    def large_pnl(self, symbol: str, pct: float, direction: str) -> None:
        """WARNING when an open position moves ±5 % or more."""
        sign = "+" if pct >= 0 else ""
        sev  = AlertSeverity.WARNING if abs(pct) >= 5 else AlertSeverity.INFO
        self.send(Alert(
            severity   = sev,
            title      = f"Large P&L: {symbol} {sign}{pct:.2f}%",
            body       = f"{symbol} {direction} position moved {sign}{pct:.2f}% since entry.",
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = f"large_pnl:{symbol}:{direction}",
        ))

    def data_feed_down(self, feed_name: str, error: str) -> None:
        """CRITICAL alert when a market-data feed becomes unavailable."""
        self.send(Alert(
            severity   = AlertSeverity.CRITICAL,
            title      = f"Data Feed Down: {feed_name}",
            body       = f"Feed '{feed_name}' unavailable: {error}",
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = f"data_feed_down:{feed_name}",
        ))

    def api_lost(self, error: str) -> None:
        """CRITICAL alert when the broker API becomes unreachable."""
        self.send(Alert(
            severity   = AlertSeverity.CRITICAL,
            title      = "Broker API Connection Lost",
            body       = f"Alpaca API unreachable: {error}",
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = "api_lost",
        ))

    def hmm_retrained(self, n_states: int, bic: float) -> None:
        """INFO alert after a successful weekly HMM retrain."""
        self.send(Alert(
            severity   = AlertSeverity.INFO,
            title      = f"HMM Retrained ({n_states} states)",
            body       = f"Weekly retrain complete. States: {n_states}, BIC: {bic:.2f}",
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = "hmm_retrained",
        ))

    def flicker_exceeded(self, rate: float, threshold: float) -> None:
        """WARNING when regime flicker rate exceeds the configured threshold."""
        self.send(Alert(
            severity   = AlertSeverity.WARNING,
            title      = f"Regime Flicker: {rate:.1f} > {threshold:.1f}",
            body       = (
                f"Flicker rate {rate:.1f} exceeds threshold {threshold:.1f}. "
                "Signal sizes halved until stability is restored."
            ),
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = "flicker_exceeded",
        ))

    def order_error(self, symbol: str, error: str) -> None:
        """WARNING when an order is rejected or encounters an API error."""
        self.send(Alert(
            severity   = AlertSeverity.WARNING,
            title      = f"Order Error: {symbol}",
            body       = error,
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = f"order_error:{symbol}",
        ))

    def risk_breach(
        self,
        event: str,
        details: str,
        severity: AlertSeverity = AlertSeverity.WARNING,
    ) -> None:
        """Emit a risk-validation failure alert."""
        self.send(Alert(
            severity   = severity,
            title      = f"Risk Breach: {event}",
            body       = details,
            timestamp  = datetime.now(tz=timezone.utc),
            dedupe_key = f"risk_breach:{event}",
        ))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _is_rate_limited(self, dedupe_key: str) -> bool:
        last = self._last_sent.get(dedupe_key)
        if last is None:
            return False
        return (datetime.now(tz=timezone.utc) - last) < timedelta(minutes=self.rate_limit_minutes)

    def _dispatch_console(self, alert: Alert) -> None:
        sev   = alert.severity.value
        style = _STYLES.get(sev, "white")
        icon  = _ICONS.get(sev, "")
        ts    = alert.timestamp.strftime("%H:%M:%S")
        self._console.print(
            f"[{style}]{icon}[{ts}] {alert.title}[/{style}]"
            f"  [dim]{alert.body}[/dim]"
        )

    def _dispatch_email(self, alert: Alert) -> None:
        cfg = self._email_cfg
        msg = EmailMessage()
        msg["Subject"] = f"[regime-trader] {alert.severity.value}: {alert.title}"
        msg["From"]    = cfg.get("user", "")
        msg["To"]      = cfg.get("to", "")
        msg.set_content(
            f"{alert.title}\n\n{alert.body}\n\nTime: {alert.timestamp.isoformat()}"
        )
        try:
            ctx = ssl.create_default_context()
            with smtplib.SMTP_SSL(
                cfg["smtp_host"], cfg.get("smtp_port", 465), context=ctx
            ) as srv:
                srv.login(cfg["user"], cfg["password"])
                srv.send_message(msg)
        except Exception as exc:
            self._console.print(f"[dim]Email alert failed: {exc}[/dim]")

    def _dispatch_webhook(self, alert: Alert) -> None:
        try:
            import requests  # optional dependency
            requests.post(
                self._webhook,
                json={
                    "severity":  alert.severity.value,
                    "title":     alert.title,
                    "body":      alert.body,
                    "timestamp": alert.timestamp.isoformat(),
                },
                timeout=5,
            )
        except Exception as exc:
            self._console.print(f"[dim]Webhook alert failed: {exc}[/dim]")
