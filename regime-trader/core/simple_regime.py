"""Simple rules-based regime detector — MA200 + VIX level.

Runs in parallel with the HMM and provides a sanity-check veto.  When HMM
and rules disagree by more than one severity tier, the HMM confidence is
penalized so the orchestrator halves position sizes (uncertainty mode).

Usage in main.py / backtester:
    detector = SimpleRegimeDetector()
    simple_label = detector.classify(spy_bars, vix_level)
    hmm_sev   = _REGIME_SEVERITY.get(regime_state.confirmed_label, 4)
    simple_sev = _REGIME_SEVERITY.get(simple_label, 4)
    if abs(hmm_sev - simple_sev) >= 2:
        # Treat as uncertain — signal sizes will be halved by orchestrator
        is_flickering = True
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Severity map mirrors main.py/_REGIME_SEVERITY (duplicated here to avoid circular import)
_SEV: dict[str, int] = {
    "CRASH": 0, "STRONG_BEAR": 1, "BEAR": 2, "WEAK_BEAR": 3,
    "NEUTRAL": 4, "WEAK_BULL": 5, "BULL": 6, "STRONG_BULL": 7, "EUPHORIA": 8,
}

# VIX thresholds — chosen from empirical VIX history
_VIX_CRASH  = 40.0   # >40: crash / acute crisis
_VIX_BEAR   = 25.0   # 25-40: elevated fear / bear market
_VIX_CAUTION = 18.0  # 18-25: caution zone


@dataclass
class SimpleRegimeResult:
    label: str          # same label space as HMM (BULL, BEAR, CRASH, …)
    severity: int       # 0 (crash) → 8 (euphoria)
    above_ma200: bool
    vix_level: Optional[float]
    reasoning: str


class SimpleRegimeDetector:
    """Two-factor rules-based regime classifier.

    Factor 1 — price vs 200-day MA:
        price > MA200  → bullish price structure
        price < MA200  → bearish price structure

    Factor 2 — VIX level (optional; degrades gracefully when not available):
        VIX < 18       → calm / low risk premium
        VIX 18-25      → cautious zone
        VIX 25-40      → elevated fear
        VIX > 40       → crash / acute stress

    The two factors are combined into a five-bucket label:
        STRONG_BULL, BULL, NEUTRAL, BEAR, CRASH
    """

    def __init__(self, ma_window: int = 200) -> None:
        self.ma_window = ma_window

    def classify(
        self,
        spy_bars: pd.DataFrame,
        vix_level: Optional[float] = None,
    ) -> SimpleRegimeResult:
        """Classify the current regime from SPY bars and an optional VIX reading.

        Args:
            spy_bars: OHLCV DataFrame for SPY (or a broad market proxy).
                      Needs at least ma_window rows; uses only close prices.
            vix_level: Latest VIX close.  Pass None when unavailable; the
                       classifier falls back to price-only mode.

        Returns:
            SimpleRegimeResult with a label in the same space as HMM labels.
        """
        if len(spy_bars) < self.ma_window:
            return SimpleRegimeResult(
                label="NEUTRAL", severity=_SEV["NEUTRAL"],
                above_ma200=False, vix_level=vix_level,
                reasoning=f"insufficient bars ({len(spy_bars)} < {self.ma_window}) — defaulting to NEUTRAL",
            )

        close   = spy_bars["close"]
        ma200   = float(close.rolling(self.ma_window, min_periods=self.ma_window).mean().iloc[-1])
        price   = float(close.iloc[-1])
        above   = price > ma200

        # 5-level crash check: if VIX is extreme, override price structure
        if vix_level is not None and vix_level > _VIX_CRASH:
            label     = "CRASH"
            reasoning = f"VIX={vix_level:.1f} > {_VIX_CRASH} → crash regime"
        elif vix_level is not None and vix_level > _VIX_BEAR:
            label     = "BEAR"
            reasoning = f"VIX={vix_level:.1f} > {_VIX_BEAR}, price {'above' if above else 'below'} MA200"
        elif above:
            if vix_level is not None and vix_level < _VIX_CAUTION:
                label     = "STRONG_BULL"
                reasoning = f"price > MA200 and VIX={vix_level:.1f} < {_VIX_CAUTION}"
            else:
                label     = "BULL"
                reasoning = f"price > MA200 (MA200={ma200:.2f}); VIX={vix_level}"
        else:
            if vix_level is not None and vix_level > _VIX_BEAR:
                label     = "BEAR"
                reasoning = f"price < MA200 and VIX={vix_level:.1f} elevated"
            else:
                label     = "NEUTRAL"
                reasoning = f"price < MA200 (MA200={ma200:.2f}) but VIX not elevated"

        sev = _SEV.get(label, 4)
        logger.debug("SimpleRegime: %s (sev=%d) — %s", label, sev, reasoning)

        return SimpleRegimeResult(
            label=label, severity=sev,
            above_ma200=above, vix_level=vix_level,
            reasoning=reasoning,
        )

    def agrees_with_hmm(
        self,
        hmm_label: str,
        spy_bars: pd.DataFrame,
        vix_level: Optional[float] = None,
        max_severity_gap: int = 2,
    ) -> tuple[bool, SimpleRegimeResult]:
        """Return (agrees, simple_result).

        agrees=False means the two models disagree by ≥ max_severity_gap tiers,
        which the caller should treat as high uncertainty → halve position sizes.
        """
        result  = self.classify(spy_bars, vix_level)
        hmm_sev = _SEV.get(hmm_label, 4)
        gap     = abs(hmm_sev - result.severity)
        agrees  = gap < max_severity_gap

        if not agrees:
            logger.warning(
                "SimpleRegime disagrees with HMM: simple=%s (sev=%d) vs HMM=%s (sev=%d) "
                "gap=%d ≥ %d — flagging as uncertain.",
                result.label, result.severity, hmm_label, hmm_sev,
                gap, max_severity_gap,
            )
        return agrees, result
