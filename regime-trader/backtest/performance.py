"""Performance metrics: Sharpe, drawdown, regime breakdowns, benchmarks."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

try:
    from rich.console import Console
    from rich.table import Table
    from rich import box
    _RICH = True
except ImportError:
    _RICH = False

logger = logging.getLogger(__name__)

TRADING_DAYS = 252


# ── Metrics dataclass ──────────────────────────────────────────────────────────

@dataclass
class PerformanceMetrics:
    # Returns
    total_return: float
    annualised_return: float
    annualised_vol: float

    # Risk-adjusted
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float

    # Drawdown
    max_drawdown: float
    avg_drawdown: float
    max_drawdown_duration_bars: int

    # Trade stats
    n_trades: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    avg_holding_bars: float

    # Regime breakdowns
    regime_metrics: dict = field(default_factory=dict)
    confidence_metrics: dict = field(default_factory=dict)

    # Worst-case
    worst_day: float = 0.0
    worst_week: float = 0.0
    worst_month: float = 0.0
    max_consecutive_losses: int = 0
    longest_underwater_bars: int = 0

    # vs benchmark
    benchmark_return: Optional[float] = None
    alpha: Optional[float] = None
    beta: Optional[float] = None
    information_ratio: Optional[float] = None


# ── Analyzer ───────────────────────────────────────────────────────────────────

class PerformanceAnalyzer:
    """Computes a comprehensive set of metrics from a BacktestResult.

    All annualisation uses 252 trading days.
    """

    TRADING_DAYS = 252

    def __init__(self, risk_free_rate: float = 0.045) -> None:
        self.risk_free_rate = risk_free_rate

    # ── Public ─────────────────────────────────────────────────────────────────

    def compute(
        self,
        equity_curve: pd.Series,
        trades: pd.DataFrame,
        regime_labels: pd.Series,
        benchmark: Optional[pd.Series] = None,
        regime_confidence: Optional[pd.Series] = None,
    ) -> PerformanceMetrics:
        """Compute all metrics for a completed backtest."""
        if len(equity_curve) < 2:
            raise ValueError("equity_curve must have at least 2 bars")

        returns = equity_curve.pct_change().dropna()

        total_ret = float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1)
        n_years   = len(returns) / self.TRADING_DAYS
        ann_ret   = float((1 + total_ret) ** (1 / n_years) - 1) if n_years > 0 else 0.0
        ann_vol   = float(returns.std(ddof=1) * np.sqrt(self.TRADING_DAYS))

        sr   = self.sharpe(returns)
        so   = self.sortino(returns)
        cal  = self.calmar(equity_curve)
        mdd  = self.max_drawdown(equity_curve)
        dd_s = self.drawdown_series(equity_curve)
        avg_dd = float(dd_s.mean())
        mdd_dur = self._max_drawdown_duration(equity_curve)

        trade_stats = self._trade_stats(trades)
        worst     = self._worst_case(returns, equity_curve)
        regime_m  = self.regime_breakdown(returns, regime_labels)
        conf_m    = (
            self._confidence_breakdown(returns, regime_confidence)
            if regime_confidence is not None else {}
        )

        alpha, beta, ir = None, None, None
        bm_ret = None
        if benchmark is not None and len(benchmark) > 1:
            bm_returns = benchmark.pct_change().dropna()
            bm_ret = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1)
            alpha, beta, ir = self.benchmark_stats(returns, bm_returns)

        return PerformanceMetrics(
            total_return=total_ret,
            annualised_return=ann_ret,
            annualised_vol=ann_vol,
            sharpe_ratio=sr,
            sortino_ratio=so,
            calmar_ratio=cal,
            max_drawdown=mdd,
            avg_drawdown=avg_dd,
            max_drawdown_duration_bars=mdd_dur,
            n_trades=trade_stats["n_trades"],
            win_rate=trade_stats["win_rate"],
            avg_win=trade_stats["avg_win"],
            avg_loss=trade_stats["avg_loss"],
            profit_factor=trade_stats["profit_factor"],
            avg_holding_bars=trade_stats["avg_holding_bars"],
            regime_metrics=regime_m,
            confidence_metrics=conf_m,
            worst_day=worst["worst_day"],
            worst_week=worst["worst_week"],
            worst_month=worst["worst_month"],
            max_consecutive_losses=worst["max_consecutive_losses"],
            longest_underwater_bars=worst["longest_underwater_bars"],
            benchmark_return=bm_ret,
            alpha=alpha,
            beta=beta,
            information_ratio=ir,
        )

    def sharpe(self, returns: pd.Series) -> float:
        """Annualised Sharpe ratio."""
        if len(returns) < 2:
            return 0.0
        excess = returns - self.risk_free_rate / self.TRADING_DAYS
        std = excess.std(ddof=1)
        return float(excess.mean() / std * np.sqrt(self.TRADING_DAYS)) if std > 1e-10 else 0.0

    def sortino(self, returns: pd.Series) -> float:
        """Annualised Sortino ratio (downside deviation denominator)."""
        if len(returns) < 2:
            return 0.0
        excess = returns - self.risk_free_rate / self.TRADING_DAYS
        downside = excess[excess < 0]
        if len(downside) == 0:
            return float("inf")
        dd_std = downside.std(ddof=1)
        return float(excess.mean() / dd_std * np.sqrt(self.TRADING_DAYS)) if dd_std > 1e-10 else 0.0

    def max_drawdown(self, equity: pd.Series) -> float:
        """Maximum peak-to-trough drawdown as a positive fraction (e.g. 0.25 = 25%)."""
        if len(equity) < 2:
            return 0.0
        dd = 1.0 - equity / equity.cummax()
        return float(dd.max())

    def drawdown_series(self, equity: pd.Series) -> pd.Series:
        """Rolling drawdown from running peak (positive = loss)."""
        return 1.0 - equity / equity.cummax()

    def calmar(self, equity: pd.Series) -> float:
        """Annualised return / max drawdown."""
        if len(equity) < 2:
            return 0.0
        returns = equity.pct_change().dropna()
        n_years = len(returns) / self.TRADING_DAYS
        if n_years <= 0:
            return 0.0
        total_ret = float(equity.iloc[-1] / equity.iloc[0] - 1)
        ann_ret   = float((1 + total_ret) ** (1 / n_years) - 1)
        mdd = self.max_drawdown(equity)
        return float(ann_ret / mdd) if mdd > 1e-10 else float("inf")

    def regime_breakdown(
        self,
        returns: pd.Series,
        regime_labels: pd.Series,
    ) -> dict:
        """Per-regime Sharpe, mean daily return, vol, and time fraction."""
        aligned = pd.concat([returns, regime_labels], axis=1, join="inner")
        if aligned.empty:
            return {}
        aligned.columns = ["ret", "regime"]
        aligned = aligned.dropna()
        total = len(aligned)
        result = {}
        for label, group in aligned.groupby("regime"):
            result[str(label)] = {
                "pct_time":        len(group) / total,
                "mean_daily_ret":  float(group["ret"].mean()),
                "vol_daily":       float(group["ret"].std(ddof=1)) if len(group) > 1 else 0.0,
                "sharpe":          self.sharpe(group["ret"]),
                "n_bars":          len(group),
            }
        return result

    def benchmark_stats(
        self,
        portfolio_returns: pd.Series,
        benchmark_returns: pd.Series,
    ) -> tuple[float, float, float]:
        """Return (alpha_annual, beta, information_ratio) vs benchmark."""
        aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1, join="inner").dropna()
        if len(aligned) < 2:
            return 0.0, 1.0, 0.0
        p = aligned.iloc[:, 0]
        b = aligned.iloc[:, 1]
        b_var = float(b.var(ddof=1))
        beta  = float(np.cov(p, b, ddof=1)[0, 1] / b_var) if b_var > 1e-12 else 1.0
        alpha_daily = float(p.mean() - beta * b.mean())
        alpha = alpha_daily * self.TRADING_DAYS
        tracking = float((p - b).std(ddof=1)) * np.sqrt(self.TRADING_DAYS)
        ir = float((p - b).mean() / (p - b).std(ddof=1) * np.sqrt(self.TRADING_DAYS)) if tracking > 1e-10 else 0.0
        return alpha, beta, ir

    # ── Private helpers ────────────────────────────────────────────────────────

    def _confidence_breakdown(
        self, returns: pd.Series, confidence: pd.Series
    ) -> dict:
        """Per-confidence-bucket performance."""
        aligned = pd.concat([returns, confidence], axis=1, join="inner").dropna()
        if aligned.empty:
            return {}
        aligned.columns = ["ret", "conf"]
        bins   = [-0.01, 0.5, 0.6, 0.7, 1.01]
        labels = ["<50%", "50-60%", "60-70%", ">=70%"]
        aligned["bucket"] = pd.cut(aligned["conf"], bins=bins, labels=labels)
        result = {}
        for bucket in labels:
            sub = aligned[aligned["bucket"] == bucket]
            if len(sub) == 0:
                continue
            result[bucket] = {
                "n_bars":         len(sub),
                "mean_daily_ret": float(sub["ret"].mean()),
                "sharpe":         self.sharpe(sub["ret"]),
                "win_rate":       float((sub["ret"] > 0).mean()),
            }
        return result

    def _trade_stats(self, trades: pd.DataFrame) -> dict:
        defaults = {
            "n_trades": 0, "win_rate": 0.5,
            "avg_win": 0.0, "avg_loss": 0.0,
            "profit_factor": 1.0, "avg_holding_bars": 0.0,
        }
        if trades is None or len(trades) == 0:
            return defaults

        n_trades = int(len(trades))

        closed = trades[trades.get("realized_pnl", pd.Series(dtype=float)).fillna(0.0) != 0]["realized_pnl"] if "realized_pnl" in trades.columns else pd.Series(dtype=float)
        if len(closed) == 0:
            return {**defaults, "n_trades": n_trades}

        wins   = closed[closed > 0]
        losses = closed[closed < 0]
        win_rate = float(len(wins) / len(closed))
        avg_win  = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(losses.mean()) if len(losses) > 0 else 0.0
        profit_factor = (
            float(wins.sum() / abs(losses.sum()))
            if len(losses) > 0 and losses.sum() != 0
            else float("inf")
        )

        # Average holding period: total bars / (number of buy trades)
        buy_count = int((trades.get("action", pd.Series(dtype=str)) == "BUY").sum()) if "action" in trades.columns else 1
        avg_hold = float(n_trades / buy_count) if buy_count > 0 else 0.0

        return {
            "n_trades":         n_trades,
            "win_rate":         win_rate,
            "avg_win":          avg_win,
            "avg_loss":         avg_loss,
            "profit_factor":    profit_factor,
            "avg_holding_bars": avg_hold,
        }

    def _max_drawdown_duration(self, equity: pd.Series) -> int:
        """Maximum drawdown duration in bars."""
        if len(equity) < 2:
            return 0
        peak = equity.cummax()
        in_dd = equity < peak
        max_dur, cur_dur = 0, 0
        for v in in_dd:
            cur_dur = cur_dur + 1 if v else 0
            max_dur = max(max_dur, cur_dur)
        return max_dur

    def _worst_case(self, returns: pd.Series, equity: pd.Series) -> dict:
        worst_day   = float(returns.min()) if len(returns) else 0.0
        worst_week  = float(returns.rolling(5).sum().min()) if len(returns) >= 5 else worst_day
        worst_month = float(returns.rolling(21).sum().min()) if len(returns) >= 21 else worst_day

        max_consec = 0
        cur = 0
        for r in returns:
            cur = cur + 1 if r < 0 else 0
            max_consec = max(max_consec, cur)

        # Longest time underwater
        dd = self.drawdown_series(equity)
        uw, max_uw = 0, 0
        for v in dd:
            uw = uw + 1 if v > 0 else 0
            max_uw = max(max_uw, uw)

        return {
            "worst_day":               worst_day,
            "worst_week":              worst_week,
            "worst_month":             worst_month,
            "max_consecutive_losses":  max_consec,
            "longest_underwater_bars": max_uw,
        }


# ── Terminal report ────────────────────────────────────────────────────────────

def print_report(
    metrics: PerformanceMetrics,
    benchmarks: Optional[dict] = None,
    title: str = "BACKTEST REPORT",
) -> None:
    """Print a formatted performance report to stdout."""
    if _RICH:
        _print_rich(metrics, benchmarks, title)
    else:
        _print_plain(metrics, benchmarks, title)


def _print_rich(metrics: PerformanceMetrics, benchmarks: Optional[dict], title: str) -> None:
    console = Console()
    console.rule(f"[bold cyan]{title}[/bold cyan]")

    # Core metrics table
    t = Table(show_header=True, header_style="bold", box=box.SIMPLE)
    t.add_column("Metric", style="cyan", min_width=30)
    t.add_column("Value", justify="right")

    def pct(v): return f"{v:+.2%}"
    def f2(v):  return f"{v:.2f}"

    rows = [
        ("Total return",          pct(metrics.total_return)),
        ("CAGR",                  pct(metrics.annualised_return)),
        ("Ann. volatility",       pct(metrics.annualised_vol)),
        ("Sharpe ratio",          f2(metrics.sharpe_ratio)),
        ("Sortino ratio",         f2(metrics.sortino_ratio)),
        ("Calmar ratio",          f2(metrics.calmar_ratio)),
        ("Max drawdown",          pct(-metrics.max_drawdown)),
        ("Max DD duration (bars)",str(metrics.max_drawdown_duration_bars)),
        ("Avg drawdown",          pct(-metrics.avg_drawdown)),
        ("Number of trades",      str(metrics.n_trades)),
        ("Win rate",              f"{metrics.win_rate:.1%}"),
        ("Avg win",               f"${metrics.avg_win:,.0f}"),
        ("Avg loss",              f"${metrics.avg_loss:,.0f}"),
        ("Profit factor",         f2(metrics.profit_factor)),
        ("Worst day",             pct(metrics.worst_day)),
        ("Worst week",            pct(metrics.worst_week)),
        ("Worst month",           pct(metrics.worst_month)),
        ("Max consecutive losses",str(metrics.max_consecutive_losses)),
        ("Longest underwater",    f"{metrics.longest_underwater_bars} bars"),
    ]
    if metrics.alpha is not None:
        rows += [
            ("Alpha (annual)",  pct(metrics.alpha)),
            ("Beta",            f"{metrics.beta:.3f}"),
            ("Info ratio",      f2(metrics.information_ratio)),
        ]
    for label, val in rows:
        t.add_row(label, val)
    console.print(t)

    # Regime breakdown
    if metrics.regime_metrics:
        console.rule("[bold]Regime Breakdown[/bold]")
        rt = Table(show_header=True, header_style="bold", box=box.SIMPLE)
        for col in ("Regime", "% Time", "Mean Ret/Day", "Ann. Vol", "Sharpe", "N Bars"):
            rt.add_column(col)
        for label, m in sorted(metrics.regime_metrics.items()):
            rt.add_row(
                label,
                f"{m['pct_time']:.1%}",
                f"{m['mean_daily_ret']:+.4f}",
                f"{m['vol_daily'] * np.sqrt(252):.2%}",
                f"{m['sharpe']:.2f}",
                str(m["n_bars"]),
            )
        console.print(rt)

    # Confidence breakdown
    if metrics.confidence_metrics:
        console.rule("[bold]Confidence Buckets[/bold]")
        ct = Table(show_header=True, header_style="bold", box=box.SIMPLE)
        for col in ("Confidence", "N Bars", "Mean Ret/Day", "Sharpe", "Win Rate"):
            ct.add_column(col)
        for bucket, m in metrics.confidence_metrics.items():
            ct.add_row(
                bucket,
                str(m["n_bars"]),
                f"{m['mean_daily_ret']:+.4f}",
                f"{m['sharpe']:.2f}",
                f"{m['win_rate']:.1%}",
            )
        console.print(ct)

    # Benchmarks
    if benchmarks:
        console.rule("[bold]Benchmark Comparison[/bold]")
        bt = Table(show_header=True, header_style="bold", box=box.SIMPLE)
        for col in ("Benchmark", "Total Return"):
            bt.add_column(col)
        for name, eq in benchmarks.items():
            if isinstance(eq, pd.Series) and len(eq) > 1:
                ret = eq.iloc[-1] / eq.iloc[0] - 1
                bt.add_row(name, f"{ret:+.2%}")
        console.print(bt)


def _print_plain(metrics: PerformanceMetrics, benchmarks: Optional[dict], title: str) -> None:
    sep = "=" * 60
    print(sep)
    print(f"  {title}")
    print(sep)
    print(f"  Total return:           {metrics.total_return:+.2%}")
    print(f"  CAGR:                   {metrics.annualised_return:+.2%}")
    print(f"  Ann. vol:               {metrics.annualised_vol:.2%}")
    print(f"  Sharpe:                 {metrics.sharpe_ratio:.2f}")
    print(f"  Sortino:                {metrics.sortino_ratio:.2f}")
    print(f"  Calmar:                 {metrics.calmar_ratio:.2f}")
    print(f"  Max drawdown:           {-metrics.max_drawdown:.2%}")
    print(f"  Max DD duration:        {metrics.max_drawdown_duration_bars} bars")
    print(f"  Trades:                 {metrics.n_trades}")
    print(f"  Win rate:               {metrics.win_rate:.1%}")
    print(f"  Profit factor:          {metrics.profit_factor:.2f}")
    print(f"  Worst day:              {metrics.worst_day:.2%}")
    print(f"  Worst week:             {metrics.worst_week:.2%}")
    print(f"  Worst month:            {metrics.worst_month:.2%}")
    print(f"  Max consec. losses:     {metrics.max_consecutive_losses}")
    print(f"  Longest underwater:     {metrics.longest_underwater_bars} bars")
    if metrics.alpha is not None:
        print(f"  Alpha (annual):         {metrics.alpha:+.2%}")
        print(f"  Beta:                   {metrics.beta:.3f}")
        print(f"  Info ratio:             {metrics.information_ratio:.2f}")

    if metrics.regime_metrics:
        print(f"\n  {'Regime':<14} {'%Time':>6} {'MeanRet':>8} {'Sharpe':>7} {'Bars':>6}")
        print("  " + "-" * 46)
        for label, m in sorted(metrics.regime_metrics.items()):
            print(
                f"  {label:<14} {m['pct_time']:>6.1%} "
                f"{m['mean_daily_ret']:>+8.4f} {m['sharpe']:>7.2f} {m['n_bars']:>6d}"
            )

    if benchmarks:
        print(f"\n  Benchmarks:")
        for name, eq in benchmarks.items():
            if isinstance(eq, pd.Series) and len(eq) > 1:
                ret = eq.iloc[-1] / eq.iloc[0] - 1
                print(f"    {name:<20} {ret:+.2%}")
    print(sep)


# ── CSV export ─────────────────────────────────────────────────────────────────

def to_csv(result, output_dir: str = "backtest_output") -> None:
    """Write equity_curve, trade_log, regime_history, benchmark_comparison to CSV.

    Args:
        result: BacktestResult from Backtester.run().
        output_dir: Directory to create (will be created if missing).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    result.equity_curve.to_csv(os.path.join(output_dir, "equity_curve.csv"), header=["equity"])

    if result.trades is not None and len(result.trades) > 0:
        result.trades.to_csv(os.path.join(output_dir, "trade_log.csv"), index=False)

    regime_df = pd.concat([result.regime_labels, result.regime_confidence], axis=1)
    regime_df.columns = ["regime", "confidence"]
    regime_df.to_csv(os.path.join(output_dir, "regime_history.csv"))

    if result.benchmarks:
        bm_rows = []
        for name, eq in result.benchmarks.items():
            if isinstance(eq, pd.Series) and len(eq) > 1:
                ret = float(eq.iloc[-1] / eq.iloc[0] - 1)
                bm_rows.append({"benchmark": name, "total_return": ret})
        if bm_rows:
            pd.DataFrame(bm_rows).to_csv(
                os.path.join(output_dir, "benchmark_comparison.csv"), index=False
            )

    logger.info("Backtest output written to %s/", output_dir)
