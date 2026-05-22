"""Streamlit web dashboard for regime-trader — run with:

    streamlit run monitoring/streamlit_app.py

Reads state_snapshot.json and the rotating log files written by Logger.
No broker credentials required; all data is sourced from local files.
Auto-refreshes every REFRESH_SECS seconds.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

# ── Paths (relative to project root when launched from there) ─────────────────

_ROOT          = Path(__file__).parent.parent
_SNAPSHOT_PATH = _ROOT / "state_snapshot.json"
_LOG_DIR       = _ROOT / "logs"
_TRADES_LOG    = _LOG_DIR / "trades.log"
_REGIME_LOG    = _LOG_DIR / "regime.log"
_ALERTS_LOG    = _LOG_DIR / "alerts.log"

REFRESH_SECS   = 5

# ── Helpers ───────────────────────────────────────────────────────────────────

def _load_snapshot() -> Optional[dict]:
    if not _SNAPSHOT_PATH.exists():
        return None
    try:
        return json.loads(_SNAPSHOT_PATH.read_text())
    except Exception:
        return None


def _tail_jsonl(path: Path, n: int = 200) -> list[dict]:
    """Read the last *n* JSON-lines from a rotating log file."""
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-n:]
        rows  = []
        for line in lines:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        return rows
    except Exception:
        return []


def _regime_color(label: str) -> str:
    return {
        "CRASH": "#e53935", "STRONG_BEAR": "#e53935", "BEAR": "#e53935",
        "WEAK_BEAR": "#fb8c00", "NEUTRAL": "#757575",
        "WEAK_BULL": "#43a047", "BULL": "#43a047",
        "STRONG_BULL": "#1b5e20", "EUPHORIA": "#0288d1",
    }.get(label, "#757575")


def _cb_color(status: str) -> str:
    if "HALT" in status:
        return "red"
    if "REDUCE" in status:
        return "orange"
    return "green"


def _fmt_pct(v: float) -> str:
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f}%"


# ── Page layout ───────────────────────────────────────────────────────────────

def _page_header(snap: dict) -> None:
    nav    = snap.get("nav", 0.0)
    regime = snap.get("regime") or {}
    label  = regime.get("label", "UNKNOWN")
    prob   = regime.get("probability", 0.0)
    bars   = snap.get("bars_processed", 0)
    filled = snap.get("orders_filled", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("NAV", f"${nav:,.2f}")
    c2.metric("Regime", label, f"{prob*100:.0f}% confidence")
    c3.metric("Bars Processed", bars)
    c4.metric("Orders Filled", filled)


def _regime_panel(snap: dict) -> None:
    regime = snap.get("regime") or {}
    label  = regime.get("label", "UNKNOWN")
    prob   = regime.get("probability", 0.0)
    color  = _regime_color(label)

    st.markdown(
        f"<div style='text-align:center'>"
        f"<h1 style='color:{color};margin:0'>{label}</h1>"
        f"<p style='color:gray'>Confidence: {prob*100:.1f}%</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _positions_panel(snap: dict) -> None:
    positions = snap.get("positions") or {}
    if not positions:
        st.info("No open positions.")
        return

    rows = []
    for sym, p in positions.items():
        entry_time = p.get("entry_time")
        if entry_time:
            try:
                dt      = datetime.fromisoformat(entry_time)
                elapsed = datetime.now(tz=timezone.utc) - dt
                held    = (
                    f"{int(elapsed.total_seconds()//60)}m" if elapsed.total_seconds() < 3600 else
                    f"{int(elapsed.total_seconds()//3600)}h" if elapsed.days == 0 else
                    f"{elapsed.days}d"
                )
            except Exception:
                held = "—"
        else:
            held = "—"

        rows.append({
            "Symbol":       sym,
            "Qty":          p.get("qty", 0),
            "Entry":        f"${p.get('avg_entry_price', 0):.2f}",
            "Stop":         f"${p.get('stop_level', 0):.2f}" if p.get("stop_level") else "—",
            "Regime@Entry": p.get("regime_at_entry", "—"),
            "Held":         held,
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


def _risk_panel(snap: dict, trades: list[dict]) -> None:
    nav = snap.get("nav", 0.0)

    # Approximate daily_open from earliest equity in today's trade log
    todays_equities = [
        r["equity"] for r in trades
        if "equity" in r and r.get("ts", "").startswith(datetime.now(tz=timezone.utc).strftime("%Y-%m-%d"))
    ]
    daily_open  = todays_equities[0]  if todays_equities else nav
    daily_pnl   = nav - daily_open
    daily_pct   = daily_pnl / daily_open * 100 if daily_open else 0.0

    # Drawdown from session peak
    all_equities = [r["equity"] for r in trades if "equity" in r]
    peak_equity  = max(all_equities) if all_equities else nav
    peak_dd      = (peak_equity - nav) / peak_equity * 100 if peak_equity else 0.0

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Daily P&L",
        f"${daily_pnl:,.2f}",
        _fmt_pct(daily_pct),
        delta_color="normal",
    )
    c2.metric(
        "Daily Drawdown",
        _fmt_pct(daily_pct if daily_pct < 0 else 0.0),
        f"limit 3%",
        delta_color="inverse",
    )
    c3.metric(
        "From Peak",
        _fmt_pct(-peak_dd),
        f"limit 10%",
        delta_color="inverse",
    )

    # Colour-coded progress bars
    dd_bar_pct  = min(abs(daily_pct) / 3.0,  1.0) * 100
    peak_bar_pct = min(peak_dd       / 10.0, 1.0) * 100

    st.progress(dd_bar_pct / 100,   text=f"Daily DD: {abs(daily_pct):.2f}% / 3%")
    st.progress(peak_bar_pct / 100, text=f"From Peak: {peak_dd:.2f}% / 10%")


def _equity_chart(trades: list[dict]) -> None:
    rows = [
        {"time": r["ts"], "equity": r["equity"]}
        for r in trades
        if "equity" in r and "ts" in r and r["equity"] > 0
    ]
    if len(rows) < 2:
        st.info("Not enough equity history for chart yet.")
        return

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).set_index("time").sort_index()
    df = df[~df.index.duplicated(keep="last")]

    st.line_chart(df["equity"], use_container_width=True)


def _regime_history(regime_rows: list[dict]) -> None:
    if not regime_rows:
        st.info("No regime history yet.")
        return

    rows = [
        {
            "time":       r.get("ts", "")[:19],
            "regime":     r.get("regime", ""),
            "confidence": f"{float(r.get('confidence', 0))*100:.1f}%",
            "stable":     r.get("is_stable", False),
        }
        for r in regime_rows[-30:]
    ]
    st.dataframe(
        pd.DataFrame(rows).iloc[::-1],
        use_container_width=True,
        hide_index=True,
    )


def _alerts_panel(alert_rows: list[dict]) -> None:
    if not alert_rows:
        st.info("No alerts yet.")
        return

    rows = [
        {
            "time":     r.get("ts", "")[:19],
            "severity": r.get("severity", ""),
            "title":    r.get("title", ""),
            "body":     r.get("body", ""),
        }
        for r in alert_rows[-20:]
    ]
    st.dataframe(
        pd.DataFrame(rows).iloc[::-1],
        use_container_width=True,
        hide_index=True,
    )


def _trade_log_panel(trades: list[dict]) -> None:
    if not trades:
        st.info("No trade history yet.")
        return

    cols = [c for c in ["ts", "symbol", "action", "qty", "price", "regime"] if c in trades[0]]
    if not cols:
        cols = list(trades[0].keys())

    df = pd.DataFrame(trades)[cols].tail(30).iloc[::-1]
    st.dataframe(df, use_container_width=True, hide_index=True)


def _session_panel(snap: dict) -> None:
    snap_time = (snap.get("snapshot_time") or "—")[:19].replace("T", " ")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Session Start",  (snap.get("session_start") or "—")[:10])
    c2.metric("Last Regime",    snap.get("last_regime", "—"))
    c3.metric("Last Daily Run", snap.get("last_daily_run") or "—")
    c4.metric("Last Train",     snap.get("last_weekly_train") or "—")
    st.caption(f"Snapshot time: {snap_time} UTC · auto-refresh {REFRESH_SECS}s")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    st.set_page_config(
        page_title = "Regime Trader",
        page_icon  = "📈",
        layout     = "wide",
    )
    st.title("📈 Regime Trader — Live Dashboard")

    snap = _load_snapshot()
    if snap is None:
        st.warning("No state snapshot found. Is the bot running?")
        time.sleep(REFRESH_SECS)
        st.rerun()
        return

    trades      = _tail_jsonl(_TRADES_LOG)
    regime_rows = _tail_jsonl(_REGIME_LOG)
    alert_rows  = _tail_jsonl(_ALERTS_LOG)

    # ── Top metrics ───────────────────────────────────────────────────
    _page_header(snap)
    st.divider()

    # ── Regime + Positions ────────────────────────────────────────────
    left, right = st.columns([1, 2])
    with left:
        st.subheader("Regime")
        _regime_panel(snap)

    with right:
        st.subheader("Open Positions")
        _positions_panel(snap)

    st.divider()

    # ── Risk gauges ───────────────────────────────────────────────────
    st.subheader("Risk Status")
    _risk_panel(snap, trades)
    st.divider()

    # ── Equity curve ──────────────────────────────────────────────────
    st.subheader("Equity Curve")
    _equity_chart(trades)
    st.divider()

    # ── Tabs: Signals · Regime history · Alerts ───────────────────────
    tab1, tab2, tab3 = st.tabs(["Trade Log", "Regime History", "Alerts"])

    with tab1:
        _trade_log_panel(trades)

    with tab2:
        _regime_history(regime_rows)

    with tab3:
        _alerts_panel(alert_rows)

    st.divider()

    # ── Session footer ────────────────────────────────────────────────
    _session_panel(snap)

    time.sleep(REFRESH_SECS)
    st.rerun()


if __name__ == "__main__":
    main()
