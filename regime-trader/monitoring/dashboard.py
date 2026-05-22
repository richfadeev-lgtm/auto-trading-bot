"""Rich-powered terminal dashboard for live portfolio monitoring."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from rich.console import Console, Group
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from rich.live import Live

from broker.position_tracker import PortfolioSnapshot, Position
from core.hmm_engine import RegimeState


# ── Colour maps ───────────────────────────────────────────────────────────────

_REGIME_COLOR: dict[str, str] = {
    "CRASH":        "bold red",
    "STRONG_BEAR":  "red",
    "BEAR":         "red",
    "WEAK_BEAR":    "dark_orange",
    "NEUTRAL":      "yellow",
    "WEAK_BULL":    "green",
    "BULL":         "green",
    "STRONG_BULL":  "bold green",
    "EUPHORIA":     "bold cyan",
}

_CB_COLOR: dict[str, str] = {
    "CLEAR":         "green",
    "REDUCE_DAILY":  "yellow",
    "REDUCE_WEEKLY": "yellow",
    "HALT_DAILY":    "red",
    "HALT_WEEKLY":   "red",
    "PEAK_DD_HALT":  "bold red",
}


# ── System-health snapshot ────────────────────────────────────────────────────

@dataclass
class SystemInfo:
    """Caller-supplied system health data for the SYSTEM panel."""
    data_feed_ok:   bool            = True
    api_latency_ms: float           = 0.0
    last_hmm_train: Optional[datetime] = None
    paper_mode:     bool            = True
    error_count:    int             = 0


# ── Dashboard ─────────────────────────────────────────────────────────────────

class Dashboard:
    """Real-time terminal UI: regime · portfolio · positions · risk · system.

    Thread-safe: :meth:`update` may be called from any thread.
    The Rich ``Live`` display redraws on its own cadence (``refresh_seconds``).

    Typical usage::

        dash = Dashboard(refresh_seconds=5)
        dash.start()
        # ... in main loop:
        dash.update(snapshot, regime_state, recent_signals, system_info, ...)
        # on shutdown:
        dash.stop()
    """

    def __init__(self, refresh_seconds: int = 5) -> None:
        self.refresh_seconds = refresh_seconds
        self._console        = Console()
        self._live: Optional[Live] = None
        self._lock           = threading.Lock()

        # Latest data (None until first update())
        self._snapshot:       Optional[PortfolioSnapshot] = None
        self._regime_state:   Optional[RegimeState]       = None
        self._recent_signals: list[dict]                  = []
        self._system:         SystemInfo                  = SystemInfo()
        self._daily_open:     float                       = 0.0
        self._weekly_open:    float                       = 0.0
        self._peak_equity:    float                       = 0.0
        self._cb_status:      str                         = "CLEAR"

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Begin Live display (non-blocking; Rich refreshes in background)."""
        rps = max(0.05, 1.0 / self.refresh_seconds)   # refreshes-per-second
        self._live = Live(
            self._render(),
            console            = self._console,
            refresh_per_second = rps,
            auto_refresh       = True,
            screen             = False,
        )
        self._live.start()

    def stop(self) -> None:
        """Tear down the Live display gracefully."""
        if self._live:
            self._live.stop()
            self._live = None

    def update(
        self,
        snapshot: PortfolioSnapshot,
        regime_state: RegimeState,
        recent_signals: list[dict],
        system: Optional[SystemInfo] = None,
        daily_open: float = 0.0,
        weekly_open: float = 0.0,
        peak_equity: float = 0.0,
        cb_status: str = "CLEAR",
    ) -> None:
        """Push new data; dashboard redraws on the next refresh tick."""
        with self._lock:
            self._snapshot       = snapshot
            self._regime_state   = regime_state
            self._recent_signals = list(recent_signals[-10:])
            self._system         = system or SystemInfo()
            self._daily_open     = daily_open
            self._weekly_open    = weekly_open
            self._peak_equity    = peak_equity
            self._cb_status      = cb_status

        if self._live:
            self._live.update(self._render())

    def render_once(self) -> None:
        """Print a static one-shot snapshot (no Live mode required)."""
        self._console.print(self._render())

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self) -> Panel:
        """Build a single bordered panel containing all six sections."""
        with self._lock:
            snap        = self._snapshot
            regime      = self._regime_state
            signals     = list(self._recent_signals)
            system      = self._system
            daily_open  = self._daily_open
            weekly_open = self._weekly_open
            peak_equity = self._peak_equity
            cb_status   = self._cb_status

        parts: list = []

        # REGIME
        parts.append(Rule("[bold]REGIME[/bold]", style="bright_blue"))
        parts.append(self._render_regime(regime))

        # PORTFOLIO
        if snap is not None:
            parts.append(Rule("[bold]PORTFOLIO[/bold]", style="bright_blue"))
            parts.append(self._render_portfolio(snap, daily_open, weekly_open))

        # POSITIONS
        if snap and snap.positions:
            parts.append(Rule("[bold]POSITIONS[/bold]", style="bright_blue"))
            parts.append(self._render_positions(snap))

        # RECENT SIGNALS
        parts.append(Rule("[bold]RECENT SIGNALS[/bold]", style="bright_blue"))
        parts.append(self._render_signals(signals))

        # RISK STATUS
        if snap is not None:
            parts.append(Rule("[bold]RISK STATUS[/bold]", style="bright_blue"))
            parts.append(self._render_risk(snap, daily_open, peak_equity, cb_status))

        # SYSTEM
        parts.append(Rule("[bold]SYSTEM[/bold]", style="bright_blue"))
        parts.append(self._render_system(system))

        return Panel(
            Group(*parts),
            title        = "[bold blue] REGIME TRADER [/bold blue]",
            border_style = "blue",
        )

    # ── Section renderers ─────────────────────────────────────────────

    def _render_regime(self, regime: Optional[RegimeState]) -> Text:
        if regime is None:
            return Text("Awaiting first regime detection…", style="dim")

        label  = regime.confirmed_label or regime.label
        color  = _REGIME_COLOR.get(label, "white")
        prob   = f"{regime.probability * 100:.0f}%"
        bars   = regime.consecutive_bars

        stability_label = (
            "[red]FLICKERING[/red]"  if regime.size_scale < 0.75 else
            "[yellow]TRANSITION[/yellow]" if regime.size_scale < 1.0 else
            "[green]STABLE[/green]"
        )
        transition_note = "  [yellow](in transition)[/yellow]" if regime.in_transition else ""

        line = (
            f"[{color}][bold]{label}[/bold] ({prob})[/{color}]"
            f"{transition_note}"
            f"   Stability: {bars} bars   {stability_label}"
        )
        return Text.from_markup(line)

    def _render_portfolio(
        self,
        snap: PortfolioSnapshot,
        daily_open: float,
        weekly_open: float,
    ) -> Text:
        nav       = snap.nav
        daily_pnl = nav - daily_open  if daily_open  else 0.0
        daily_pct = daily_pnl / daily_open * 100 if daily_open else 0.0
        alloc_pct = snap.gross_exposure * 100

        d_color = "green" if daily_pnl >= 0 else "red"
        sign    = "+" if daily_pnl >= 0 else ""

        line = (
            f"Equity: [bold]${nav:>12,.2f}[/bold]   "
            f"Daily: [{d_color}]{sign}${daily_pnl:,.2f} ({sign}{daily_pct:.2f}%)[/{d_color}]\n"
            f"Allocation: {alloc_pct:.1f}%   "
            f"Leverage: {snap.leverage:.2f}x   "
            f"Cash: ${snap.cash:,.2f}"
        )
        return Text.from_markup(line)

    def _render_positions(self, snap: PortfolioSnapshot) -> Table:
        t = Table(
            show_header  = True,
            header_style = "bold dim",
            box          = None,
            padding      = (0, 1),
            expand       = True,
        )
        t.add_column("Symbol", style="bold white", width=8)
        t.add_column("Side",   width=5)
        t.add_column("Price",  justify="right", width=10)
        t.add_column("P&L",    justify="right", width=12)
        t.add_column("Stop",   justify="right", width=10)
        t.add_column("Wt%",    justify="right", width=6)
        t.add_column("Held",   justify="right", width=8)

        for pos in snap.positions:
            cost     = pos.avg_entry_price * pos.qty
            pnl_pct  = (pos.unrealized_pnl / cost * 100) if cost else 0.0
            d_color  = "green" if pnl_pct >= 0 else "red"
            sign     = "+" if pnl_pct >= 0 else ""
            pnl_str  = f"[{d_color}]{sign}{pnl_pct:.2f}%[/{d_color}]"
            stop_str = f"${pos.stop_level:.2f}" if pos.stop_level else "—"
            hp       = pos.holding_period
            if hp is None:
                held = "—"
            elif hp.total_seconds() < 3600:
                held = f"{int(hp.total_seconds()//60)}m"
            elif hp.total_seconds() < 86400:
                held = f"{int(hp.total_seconds()//3600)}h"
            else:
                held = f"{hp.days}d"

            t.add_row(
                pos.symbol,
                "LONG",
                f"${pos.current_price:.2f}",
                pnl_str,
                stop_str,
                f"{pos.weight*100:.1f}",
                held,
            )
        return t

    def _render_signals(self, signals: list[dict]) -> Table:
        t = Table(show_header=False, box=None, padding=(0, 1), expand=True)
        t.add_column("Time",   width=9,  style="dim")
        t.add_column("Symbol", width=6,  style="bold")
        t.add_column("Action", width=6)
        t.add_column("Size",   width=6,  justify="right")
        t.add_column("Regime", width=14)
        t.add_column("Status", width=10)

        if not signals:
            t.add_row("—", "—", "—", "—", "—", "[dim]none yet[/dim]")
            return t

        for sig in reversed(signals[-8:]):
            ts  = (sig.get("time") or "")[-8:]
            sym = sig.get("symbol", "")
            act = sig.get("action", "")
            sz  = f"{sig.get('size', 0)*100:.0f}%"
            reg = sig.get("regime", "")
            if sig.get("approved"):
                status = "[green]APPROVED[/green]"
            elif "rejection" in sig:
                status = "[red]REJECTED[/red]"
            else:
                status = "[yellow]PENDING[/yellow]"
            t.add_row(ts, sym, act, sz, reg, status)

        return t

    def _render_risk(
        self,
        snap: PortfolioSnapshot,
        daily_open: float,
        peak_equity: float,
        cb_status: str,
    ) -> Text:
        nav      = snap.nav
        daily_dd = (daily_open - nav) / daily_open * 100 if daily_open > 0 else 0.0
        peak_dd  = (peak_equity - nav) / peak_equity * 100 if peak_equity > 0 else 0.0

        def _color(val: float, warn: float, halt: float) -> str:
            return "red" if val >= halt else "yellow" if val >= warn else "green"

        d_col  = _color(daily_dd, 1.5, 3.0)
        p_col  = _color(peak_dd,  5.0, 10.0)
        d_icon = "🛑" if daily_dd >= 3.0 else "⚠️ " if daily_dd >= 1.5 else "✅"
        p_icon = "🛑" if peak_dd  >= 10.0 else "⚠️ " if peak_dd  >= 5.0 else "✅"

        cb_col  = _CB_COLOR.get(cb_status, "white")
        cb_icon = "🛑" if "HALT" in cb_status else "⚠️ " if "REDUCE" in cb_status else "✅"

        line = (
            f"Daily DD: [{d_col}]{daily_dd:.2f}%/3%[/{d_col}] {d_icon}   "
            f"From Peak: [{p_col}]{peak_dd:.2f}%/10%[/{p_col}] {p_icon}\n"
            f"Circuit Breaker: [{cb_col}]{cb_icon} {cb_status}[/{cb_col}]"
        )
        return Text.from_markup(line)

    def _render_system(self, system: SystemInfo) -> Text:
        data_icon = "✅" if system.data_feed_ok else "[red]❌ DOWN[/red]"
        api_str   = (
            f"✅ {system.api_latency_ms:.0f}ms"
            if system.api_latency_ms > 0 else "✅"
        )

        if system.last_hmm_train:
            delta   = datetime.now(tz=timezone.utc) - system.last_hmm_train
            hmm_str = "today" if delta.days == 0 else f"{delta.days}d ago"
        else:
            hmm_str = "—"

        mode_str = (
            "[yellow]PAPER[/yellow]" if system.paper_mode
            else "[bold red]LIVE ⚠️[/bold red]"
        )
        err_str = (
            f"   [red]Errors: {system.error_count}[/red]"
            if system.error_count else ""
        )

        line = (
            f"Data: {data_icon}   "
            f"API: {api_str}   "
            f"HMM: {hmm_str}   "
            f"{mode_str}"
            f"{err_str}"
        )
        return Text.from_markup(line)
