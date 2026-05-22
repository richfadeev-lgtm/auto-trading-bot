"""Crash injection, gap simulation, and Monte Carlo stress testing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Callable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Scenario types ─────────────────────────────────────────────────────────────

class ScenarioType(Enum):
    FLASH_CRASH       = auto()   # Single-bar shock then partial recovery
    PROLONGED_BEAR    = auto()   # Multi-bar trending drawdown
    VOLATILITY_SPIKE  = auto()   # Sudden vol expansion, close-to-close unchanged
    GAP_DOWN          = auto()   # Overnight gap; open << prior close
    GAP_UP            = auto()   # Overnight gap; open >> prior close
    LIQUIDITY_CRISIS  = auto()   # Spread widening + slippage amplification


# ── Data containers ────────────────────────────────────────────────────────────

@dataclass
class StressScenario:
    scenario_type: ScenarioType
    start_idx: int
    duration_bars: int
    magnitude: float          # severity (e.g. 0.10 = 10% shock)
    description: str


@dataclass
class StressResult:
    scenario: StressScenario
    modified_bars: dict
    equity_curve: pd.Series
    max_drawdown: float
    recovery_bars: int        # bars to recover from trough; -1 if not recovered


@dataclass
class MonteCarloCrashResult:
    """Summary from 100 Monte Carlo crash simulations."""
    n_sims: int
    mean_max_drawdown: float
    worst_max_drawdown: float
    pct_circuit_breaker_fired: float   # fraction where DD > 30%
    drawdown_percentiles: dict         # 10/25/50/75/90th percentile


@dataclass
class RegimeMisclassResult:
    """Impact of shuffling regime labels on the strategy."""
    n_sims: int
    baseline_max_dd: float
    mean_shuffled_max_dd: float
    worst_shuffled_max_dd: float
    drawdown_increase_pct: float     # (shuffled - baseline) / baseline


# ── Main class ─────────────────────────────────────────────────────────────────

class StressTest:
    """Injects stress scenarios into bar data and re-runs the backtester.

    All injection methods deep-copy the base_bars so originals are never mutated.

    Usage::

        bt = Backtester(config, hmm_cfg, strat_cfg, risk_cfg)
        stress = StressTest(base_bars)
        results = stress.run_all(lambda b: bt.run(b, symbols=["SPY"]))
    """

    # Default circuit-breaker threshold (matching BacktestConfig.max_drawdown_kill default)
    _CIRCUIT_BREAKER_DD = 0.30

    def __init__(self, base_bars: dict[str, pd.DataFrame]) -> None:
        self.base_bars = base_bars

    # ── Public: scenario runners ───────────────────────────────────────────────

    def run_scenario(
        self,
        scenario: StressScenario,
        backtest_fn: Callable[[dict[str, pd.DataFrame]], object],
    ) -> StressResult:
        """Inject a single scenario and run the provided backtest function."""
        bars = self._deep_copy_bars()

        if scenario.scenario_type == ScenarioType.FLASH_CRASH:
            bars = self.inject_flash_crash(bars, scenario.start_idx, scenario.magnitude)

        elif scenario.scenario_type in (ScenarioType.GAP_DOWN, ScenarioType.GAP_UP):
            direction = "down" if scenario.scenario_type == ScenarioType.GAP_DOWN else "up"
            bars = self.inject_gap(bars, scenario.start_idx, scenario.magnitude, direction)

        elif scenario.scenario_type == ScenarioType.VOLATILITY_SPIKE:
            bars = self.inject_vol_spike(
                bars, scenario.start_idx, scenario.duration_bars, scenario.magnitude
            )

        elif scenario.scenario_type == ScenarioType.PROLONGED_BEAR:
            bars = self.inject_prolonged_bear(
                bars, scenario.start_idx, scenario.duration_bars, scenario.magnitude
            )

        elif scenario.scenario_type == ScenarioType.LIQUIDITY_CRISIS:
            bars = self.inject_vol_spike(
                bars, scenario.start_idx, scenario.duration_bars, scenario.magnitude
            )

        try:
            result = backtest_fn(bars)
            equity = result.equity_curve
        except Exception as exc:
            logger.error("Backtest failed under scenario '%s': %s", scenario.description, exc)
            equity = pd.Series(dtype=float)

        if len(equity) < 2:
            return StressResult(
                scenario=scenario, modified_bars=bars,
                equity_curve=equity, max_drawdown=1.0, recovery_bars=-1,
            )

        running_max = equity.cummax()
        dd = 1.0 - equity / running_max
        mdd = float(dd.max())
        trough_pos = int(dd.values.argmax())
        recovery = self._compute_recovery(equity, trough_pos)

        return StressResult(
            scenario=scenario,
            modified_bars=bars,
            equity_curve=equity,
            max_drawdown=mdd,
            recovery_bars=recovery,
        )

    def run_all(
        self,
        backtest_fn: Callable[[dict[str, pd.DataFrame]], object],
    ) -> list[StressResult]:
        """Run a standard suite of stress scenarios covering all scenario types."""
        primary = next(iter(self.base_bars))
        n_bars = len(self.base_bars[primary])
        mid = n_bars // 2
        q1  = n_bars // 4

        suite = [
            StressScenario(ScenarioType.FLASH_CRASH, mid,   1,  0.10, "10% flash crash at midpoint"),
            StressScenario(ScenarioType.FLASH_CRASH, q1,    1,  0.15, "15% flash crash early"),
            StressScenario(ScenarioType.GAP_DOWN,    mid,   1,  0.05, "5% overnight gap-down"),
            StressScenario(ScenarioType.GAP_DOWN,    q1,    1,  0.08, "8% overnight gap-down early"),
            StressScenario(ScenarioType.GAP_UP,      mid,   1,  0.05, "5% overnight gap-up"),
            StressScenario(ScenarioType.VOLATILITY_SPIKE, q1, 10, 3.0, "3x vol spike 10 bars"),
            StressScenario(ScenarioType.PROLONGED_BEAR, q1,  63, 0.20, "20% bear over 63 bars"),
            StressScenario(ScenarioType.LIQUIDITY_CRISIS, mid, 5, 4.0, "Liquidity crisis 5 bars"),
        ]

        results = []
        for s in suite:
            if s.start_idx + s.duration_bars >= n_bars - 10:
                logger.debug("Skipping '%s': too close to end of data", s.description)
                continue
            logger.info("Stress test: %s", s.description)
            results.append(self.run_scenario(s, backtest_fn))

        return results

    # ── Public: Monte Carlo crash injection ────────────────────────────────────

    def run_monte_carlo_crashes(
        self,
        backtest_fn: Callable[[dict[str, pd.DataFrame]], object],
        n_sims: int = 100,
        min_crash: float = 0.05,
        max_crash: float = 0.15,
        n_crashes_per_sim: int = 10,
        rng_seed: int = 42,
    ) -> MonteCarloCrashResult:
        """Inject random crash shocks and report distribution of max drawdowns.

        Args:
            n_sims: Number of Monte Carlo simulations.
            min_crash / max_crash: Uniform range for crash magnitude.
            n_crashes_per_sim: Number of crashes injected per simulation.
        """
        primary = next(iter(self.base_bars))
        n_bars  = len(self.base_bars[primary])
        rng = np.random.default_rng(rng_seed)

        max_dds: list[float] = []
        circuit_fires = 0

        for sim in range(n_sims):
            bars = self._deep_copy_bars()
            crash_locs = rng.integers(50, n_bars - 5, size=n_crashes_per_sim)
            for loc in crash_locs:
                magnitude = float(rng.uniform(min_crash, max_crash))
                bars = self.inject_flash_crash(bars, int(loc), magnitude)

            try:
                result = backtest_fn(bars)
                equity = result.equity_curve
                if len(equity) < 2:
                    continue
                dd = 1.0 - equity / equity.cummax()
                mdd = float(dd.max())
                max_dds.append(mdd)
                if mdd > self._CIRCUIT_BREAKER_DD:
                    circuit_fires += 1
            except Exception as exc:
                logger.debug("MC sim %d failed: %s", sim, exc)

        if not max_dds:
            return MonteCarloCrashResult(
                n_sims=n_sims, mean_max_drawdown=0.0, worst_max_drawdown=0.0,
                pct_circuit_breaker_fired=0.0, drawdown_percentiles={},
            )

        arr = np.array(max_dds)
        return MonteCarloCrashResult(
            n_sims=n_sims,
            mean_max_drawdown=float(arr.mean()),
            worst_max_drawdown=float(arr.max()),
            pct_circuit_breaker_fired=circuit_fires / len(max_dds),
            drawdown_percentiles={
                p: float(np.percentile(arr, p)) for p in (10, 25, 50, 75, 90)
            },
        )

    # ── Public: regime misclassification ──────────────────────────────────────

    def run_regime_misclassification(
        self,
        base_result,
        n_sims: int = 100,
        rng_seed: int = 42,
    ) -> RegimeMisclassResult:
        """Shuffle regime labels from a completed backtest and re-simulate.

        Measures how much the strategy degrades when the HMM sends wrong signals.
        If the risk management is truly regime-independent, DD should be bounded.

        Uses the equity curve and allocation history from the base_result to
        re-simulate with scrambled allocations, avoiding re-running the full HMM.
        """
        from core.regime_strategies import LABEL_TO_STRATEGY, LowVolBullStrategy, MidVolCautiousStrategy

        if not hasattr(base_result, "regime_labels") or len(base_result.regime_labels) == 0:
            logger.warning("base_result has no regime labels; cannot run misclassification test.")
            return RegimeMisclassResult(
                n_sims=0, baseline_max_dd=0.0, mean_shuffled_max_dd=0.0,
                worst_max_drawdown=0.0, drawdown_increase_pct=0.0
            )

        # Allocation per regime tier (used to re-simulate with wrong labels)
        _TIER_ALLOC = {
            "LowVolBullStrategy":      0.95 * 1.25,
            "MidVolCautiousStrategy":  0.775,
            "HighVolDefensiveStrategy": 0.60,
        }

        def label_to_alloc(label: str) -> float:
            cls = LABEL_TO_STRATEGY.get(label, MidVolCautiousStrategy)
            return _TIER_ALLOC.get(cls.name, 0.60)

        equity = base_result.equity_curve
        regimes = base_result.regime_labels.reindex(equity.index)
        primary = next(iter(self.base_bars))
        prices  = self.base_bars[primary]["close"].reindex(equity.index)

        # Baseline max DD
        baseline_dd = float((1.0 - equity / equity.cummax()).max())

        rng = np.random.default_rng(rng_seed)
        shuffled_mdd: list[float] = []

        for _ in range(n_sims):
            shuffled_labels = rng.permutation(regimes.values)
            # Re-simulate portfolio with shuffled allocations
            cash, shares = float(equity.iloc[0]), 0.0
            sim_equity: list[float] = []
            for i, (date, label) in enumerate(zip(equity.index, shuffled_labels)):
                p = float(prices.iloc[i]) if i < len(prices) and not np.isnan(prices.iloc[i]) else (sim_equity[-1] / max(shares, 1e-6) if sim_equity else cash)
                target_w = label_to_alloc(str(label))
                nav = cash + shares * p
                if nav > 0:
                    target_sh = nav * target_w / p if p > 0 else 0
                    delta = target_sh - shares
                    cash -= delta * p
                    shares = target_sh
                sim_equity.append(cash + shares * p)

            sim_eq = pd.Series(sim_equity)
            mdd = float((1.0 - sim_eq / sim_eq.cummax()).max()) if len(sim_eq) > 1 else 0.0
            shuffled_mdd.append(mdd)

        mean_shuffled = float(np.mean(shuffled_mdd))
        worst_shuffled = float(np.max(shuffled_mdd))
        increase = (mean_shuffled - baseline_dd) / baseline_dd if baseline_dd > 1e-6 else 0.0

        return RegimeMisclassResult(
            n_sims=n_sims,
            baseline_max_dd=baseline_dd,
            mean_shuffled_max_dd=mean_shuffled,
            worst_max_drawdown=worst_shuffled,
            drawdown_increase_pct=increase,
        )

    # ── Scenario injectors ─────────────────────────────────────────────────────

    def inject_flash_crash(
        self,
        bars: dict[str, pd.DataFrame],
        start_idx: int,
        magnitude: float,
    ) -> dict[str, pd.DataFrame]:
        """Apply a single-bar shock of ``magnitude`` then 50% next-bar recovery."""
        for sym, df in bars.items():
            if start_idx >= len(df):
                continue
            df = df.copy()
            df.iloc[start_idx, df.columns.get_loc("close")] *= (1 - magnitude)
            df.iloc[start_idx, df.columns.get_loc("low")]   = min(
                df.iloc[start_idx]["low"], df.iloc[start_idx]["close"]
            )
            # Partial recovery next bar
            if start_idx + 1 < len(df):
                recovery = magnitude * 0.5
                df.iloc[start_idx + 1, df.columns.get_loc("open")] = (
                    df.iloc[start_idx]["close"] * (1 + recovery)
                    if "open" in df.columns
                    else df.iloc[start_idx + 1]["open"]
                )
            bars[sym] = df
        return bars

    def inject_gap(
        self,
        bars: dict[str, pd.DataFrame],
        start_idx: int,
        gap_pct: float,
        direction: str,   # "up" | "down"
    ) -> dict[str, pd.DataFrame]:
        """Shift open price at start_idx by gap_pct from prior close."""
        mult = 1 + gap_pct if direction == "up" else 1 - gap_pct
        for sym, df in bars.items():
            if start_idx >= len(df) or "open" not in df.columns:
                continue
            df = df.copy()
            df.iloc[start_idx, df.columns.get_loc("open")] *= mult
            # Clip open to high/low if needed
            if direction == "down":
                df.iloc[start_idx, df.columns.get_loc("low")] = min(
                    df.iloc[start_idx]["open"], df.iloc[start_idx]["low"]
                )
            else:
                df.iloc[start_idx, df.columns.get_loc("high")] = max(
                    df.iloc[start_idx]["open"], df.iloc[start_idx]["high"]
                )
            bars[sym] = df
        return bars

    def inject_vol_spike(
        self,
        bars: dict[str, pd.DataFrame],
        start_idx: int,
        duration_bars: int,
        vol_multiplier: float,
    ) -> dict[str, pd.DataFrame]:
        """Amplify high-low range for duration_bars without altering close prices."""
        end_idx = start_idx + duration_bars
        for sym, df in bars.items():
            if start_idx >= len(df):
                continue
            df = df.copy()
            slice_idx = slice(start_idx, min(end_idx, len(df)))
            close = df.iloc[slice_idx]["close"].values
            high  = df.iloc[slice_idx]["high"].values
            low   = df.iloc[slice_idx]["low"].values
            new_high = close + (high - close) * vol_multiplier
            new_low  = close - (close - low)  * vol_multiplier
            df.iloc[slice_idx, df.columns.get_loc("high")] = new_high
            df.iloc[slice_idx, df.columns.get_loc("low")]  = new_low
            bars[sym] = df
        return bars

    def inject_prolonged_bear(
        self,
        bars: dict[str, pd.DataFrame],
        start_idx: int,
        duration_bars: int,
        total_decline: float,
    ) -> dict[str, pd.DataFrame]:
        """Trend prices down by total_decline over duration_bars bars."""
        end_idx = start_idx + duration_bars
        daily_factor = (1 - total_decline) ** (1 / max(duration_bars, 1))
        for sym, df in bars.items():
            if start_idx >= len(df):
                continue
            df = df.copy()
            actual_end = min(end_idx, len(df))
            for i in range(start_idx, actual_end):
                step = i - start_idx + 1
                mult = daily_factor ** step
                for col in ("open", "high", "low", "close"):
                    if col in df.columns:
                        df.iloc[i, df.columns.get_loc(col)] *= mult
            bars[sym] = df
        return bars

    # ── Private ────────────────────────────────────────────────────────────────

    def _deep_copy_bars(self) -> dict[str, pd.DataFrame]:
        return {sym: df.copy() for sym, df in self.base_bars.items()}

    def _compute_recovery(self, equity: pd.Series, trough_pos: int) -> int:
        """Count bars from trough to first new equity high; -1 if not recovered."""
        if trough_pos >= len(equity) - 1:
            return -1
        peak_before_trough = float(equity.values[: trough_pos + 1].max())
        post = equity.values[trough_pos + 1 :]
        above = np.where(post >= peak_before_trough)[0]
        if len(above) == 0:
            return -1
        return int(above[0]) + 1   # +1: first bar after trough is "bar 1"


# ── Summary printer ────────────────────────────────────────────────────────────

def print_stress_summary(results: list[StressResult]) -> None:
    """Print a compact stress test summary table to stdout."""
    try:
        from rich.console import Console
        from rich.table import Table
        from rich import box
        console = Console()
        t = Table(title="Stress Test Results", box=box.SIMPLE, show_header=True)
        for col in ("Scenario", "Max DD", "Recovery Bars"):
            t.add_column(col)
        for r in results:
            rec = str(r.recovery_bars) if r.recovery_bars >= 0 else "Not recovered"
            t.add_row(r.scenario.description, f"{r.max_drawdown:.1%}", rec)
        console.print(t)
    except ImportError:
        print(f"\n{'Scenario':<45} {'Max DD':>8} {'Recovery':>12}")
        print("-" * 68)
        for r in results:
            rec = f"{r.recovery_bars} bars" if r.recovery_bars >= 0 else "Not recovered"
            print(f"{r.scenario.description:<45} {r.max_drawdown:>8.1%} {rec:>12}")


def print_monte_carlo_summary(mc: MonteCarloCrashResult) -> None:
    """Print Monte Carlo crash simulation summary."""
    print(f"\nMonte Carlo Crash Injection ({mc.n_sims} simulations)")
    print(f"  Mean max drawdown:      {mc.mean_max_drawdown:.2%}")
    print(f"  Worst max drawdown:     {mc.worst_max_drawdown:.2%}")
    print(f"  Circuit breaker fired:  {mc.pct_circuit_breaker_fired:.1%}")
    print("  Percentiles:")
    for p, v in mc.drawdown_percentiles.items():
        print(f"    {p}th:  {v:.2%}")
