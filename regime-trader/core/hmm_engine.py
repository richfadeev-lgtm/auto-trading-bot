"""Hidden Markov Model regime detection engine with forward-only inference."""

from __future__ import annotations

import logging
import pickle
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from hmmlearn import hmm
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from data.feature_engineering import FEAT_LOG_RETURN_1, FEAT_REALIZED_VOL

logger = logging.getLogger(__name__)

# ── Regime label tables ────────────────────────────────────────────────────────
# Labels are ordered ascending by expected return (index 0 = worst return).
REGIME_LABELS: dict[int, list[str]] = {
    3: ["BEAR", "NEUTRAL", "BULL"],
    4: ["CRASH", "BEAR", "BULL", "EUPHORIA"],
    5: ["CRASH", "BEAR", "NEUTRAL", "BULL", "EUPHORIA"],
    6: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
    7: ["CRASH", "STRONG_BEAR", "WEAK_BEAR", "NEUTRAL", "WEAK_BULL", "STRONG_BULL", "EUPHORIA"],
}

# Per-label strategy metadata: (strategy_type, max_leverage, max_position_pct, min_confidence)
_LABEL_META: dict[str, tuple[str, float, float, float]] = {
    "CRASH":       ("DEFENSIVE",  0.00, 0.10, 0.90),
    "STRONG_BEAR": ("DEFENSIVE",  0.50, 0.12, 0.80),
    "BEAR":        ("DEFENSIVE",  0.50, 0.12, 0.80),
    "WEAK_BEAR":   ("MODERATE",   0.75, 0.13, 0.70),
    "NEUTRAL":     ("MODERATE",   1.00, 0.15, 0.65),
    "WEAK_BULL":   ("GROWTH",     1.00, 0.15, 0.65),
    "BULL":        ("GROWTH",     1.25, 0.15, 0.65),
    "STRONG_BULL": ("AGGRESSIVE", 1.25, 0.15, 0.65),
    "EUPHORIA":    ("AGGRESSIVE", 1.00, 0.12, 0.75),
}


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class RegimeInfo:
    """Static metadata for one HMM state, assigned after training."""
    regime_id: int
    regime_name: str
    expected_return: float       # Mean of z-scored log_return_1 for this state
    expected_volatility: float   # Mean of z-scored realized_vol for this state
    recommended_strategy_type: str
    max_leverage_allowed: float
    max_position_size_pct: float
    min_confidence_to_act: float


@dataclass
class RegimeState:
    """Filtered regime estimate at a single point in time."""
    # Raw forward-algorithm output
    label: str               # Regime name (sorted by return, human-readable)
    state_id: int            # Raw HMM state index
    probability: float       # P(state_id | obs_1:t) — filtered confidence
    state_probabilities: np.ndarray  # Full distribution over all states

    # Temporal context
    timestamp: pd.Timestamp
    consecutive_bars: int    # Bars since the raw state last changed

    # Stability filter outputs
    is_confirmed: bool       # True once regime persisted for stability_bars
    confirmed_label: str     # Last confirmed label (what strategy acts on)
    in_transition: bool      # True while waiting for confirmation
    size_scale: float        # 1.0 confirmed, 0.75 transition, 0.5 flickering


# ── Engine ────────────────────────────────────────────────────────────────────

class HMMEngine:
    """Gaussian HMM with BIC model selection and forward-only (causal) inference.

    Training
    --------
    ``fit()`` evaluates every candidate state count in ``config['n_candidates']``
    with ``n_init`` random restarts each, computes BIC for the best run at each
    count, and selects the count with the lowest BIC.

    Inference — NO LOOK-AHEAD
    -------------------------
    All prediction uses the **forward algorithm** (filtered inference), not
    Viterbi.  Viterbi's ``predict()`` revises earlier states using future
    observations, which constitutes look-ahead bias in backtests.

    The forward pass computes P(state_t | obs_1:t) — only past and present data.
    This is mathematically causal: appending future observations to the input
    sequence cannot change the filtered estimates at earlier time steps.

    Regime Labelling
    ----------------
    States are sorted by their expected return (``means_[:, FEAT_LOG_RETURN_1]``)
    in ascending order and assigned labels from REGIME_LABELS.  The labels are
    for human readability only — the strategy layer sorts by volatility
    independently.
    """

    def __init__(self, config: dict) -> None:
        """
        Args:
            config: The ``hmm`` section of settings.yaml.
        """
        self.config = config

        # ── Model state (populated by fit()) ──────────────────────────────────
        self._model: Optional[hmm.GaussianHMM] = None
        self._n_states: Optional[int] = None
        self._selected_bic: Optional[float] = None
        self._all_bic_scores: dict[int, float] = {}
        self._training_date: Optional[datetime] = None
        self._state_to_label: dict[int, str] = {}
        self._regime_infos: dict[int, RegimeInfo] = {}

        # ── Live inference state (updated by predict_current()) ───────────────
        self._state_history: deque[int] = deque(maxlen=20)
        self._consecutive_bars: int = 0
        self._current_raw_state: Optional[int] = None
        self._confirmed_raw_state: Optional[int] = None
        self._prev_confirmed_raw_state: Optional[int] = None
        self._change_detected: bool = False   # reset after detect_regime_change()
        self._cached_log_alpha: Optional[np.ndarray] = None

    # ── Public: training ──────────────────────────────────────────────────────

    def fit(
        self,
        features: pd.DataFrame,
        warm_start_model: Optional["hmm.GaussianHMM"] = None,
    ) -> None:
        """Select best state count by BIC and fit the final model.

        Args:
            features:          Standardised feature DataFrame from FeatureEngineering,
                               shape (n_bars, n_features).  Must have ≥ min_train_bars rows.
            warm_start_model:  Previous week's fitted GaussianHMM.  When provided,
                               one training seed per matching n_states candidate is
                               initialised from the prior model's parameters instead
                               of randomly.  This preserves stable long-term structure
                               while still allowing the model to adapt to new data.
        """
        min_bars = self.config.get("min_train_bars", 252)
        if len(features) < min_bars:
            raise ValueError(
                f"min_train_bars={min_bars} not met: "
                f"got {len(features)} feature rows"
            )

        X = features.values.astype(np.float64)
        logger.info(
            "HMM training started: %d bars, %d features, candidates=%s%s",
            len(X), X.shape[1], self.config["n_candidates"],
            "  [warm-start available]" if warm_start_model is not None else "",
        )

        self._model, self._n_states = self._select_best_model(X, prev_model=warm_start_model)
        self._selected_bic = self._all_bic_scores[self._n_states]
        self._training_date = datetime.utcnow()
        self._map_states_to_regimes(X)

        # Reset live state
        self._state_history.clear()
        self._consecutive_bars = 0
        self._current_raw_state = None
        self._confirmed_raw_state = None
        self._prev_confirmed_raw_state = None
        self._cached_log_alpha = None

        logger.info(
            "HMM training complete: n_states=%d, BIC=%.2f, converged=%s, iters=%d",
            self._n_states,
            self._selected_bic,
            self._model.monitor_.converged,
            self._model.monitor_.iter,
        )

    # ── Public: batch inference (backtest / full-sequence) ────────────────────

    def predict_regime_filtered(self, features: pd.DataFrame) -> list[RegimeState]:
        """Forward-algorithm inference over a full feature sequence.

        P(state_t | obs_1:t) is computed for each t using only observations
        up to and including t.  Adding future observations beyond index T
        cannot change the filtered estimate at T — there is no look-ahead bias.

        The last log-alpha vector is cached; call ``predict_current()`` on
        subsequent single bars to extend efficiently without re-running the
        full pass.

        Args:
            features: Feature DataFrame (same schema as used during ``fit``).

        Returns:
            List of RegimeState, one per row, in the same order as ``features``.
        """
        self._check_fitted()
        X = features.values.astype(np.float64)
        log_alphas = self._forward_algorithm(X)          # (n_obs, n_states)

        # Cache last alpha for incremental use
        self._cached_log_alpha = log_alphas[-1].copy()

        probs = np.exp(log_alphas)                        # (n_obs, n_states)
        raw_states = np.argmax(probs, axis=1)             # (n_obs,)

        # Vectorised consecutive-bar counts
        consec = np.ones(len(raw_states), dtype=int)
        for t in range(1, len(raw_states)):
            consec[t] = consec[t - 1] + 1 if raw_states[t] == raw_states[t - 1] else 1

        # Stability filter: confirmed state propagates forward
        stability_n = self.config.get("stability_bars", 3)
        confirmed_raw = np.empty(len(raw_states), dtype=int)
        current_confirmed = int(raw_states[0])
        for t in range(len(raw_states)):
            if consec[t] >= stability_n:
                current_confirmed = int(raw_states[t])
            confirmed_raw[t] = current_confirmed

        # Flicker rates (changes per 20-bar window)
        flicker = np.zeros(len(raw_states), dtype=float)
        for t in range(1, len(raw_states)):
            start = max(0, t - 19)
            window = raw_states[start : t + 1]
            flicker[t] = float(np.sum(window[1:] != window[:-1]))

        flicker_thresh = self.config.get("flicker_threshold", 4)

        results: list[RegimeState] = []
        for t in range(len(features)):
            raw_s = int(raw_states[t])
            conf_s = int(confirmed_raw[t])
            p = probs[t]
            is_confirmed = consec[t] >= stability_n and raw_s == conf_s
            in_transition = raw_s != conf_s
            flickering = flicker[t] > flicker_thresh

            if flickering:
                scale = 0.5
            elif in_transition:
                scale = 0.75
            else:
                scale = 1.0

            results.append(RegimeState(
                label=self._state_to_label[raw_s],
                state_id=raw_s,
                probability=float(p[raw_s]),
                state_probabilities=p.copy(),
                timestamp=_to_timestamp(features.index[t]),
                consecutive_bars=int(consec[t]),
                is_confirmed=is_confirmed,
                confirmed_label=self._state_to_label[conf_s],
                in_transition=in_transition,
                size_scale=scale,
            ))

        return results

    def predict_regime_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Return filtered probability distribution P(state_t | obs_1:t) for all t.

        Returns:
            Array of shape (n_obs, n_states); rows sum to 1.
        """
        self._check_fitted()
        log_alphas = self._forward_algorithm(features.values.astype(np.float64))
        return np.exp(log_alphas)

    # ── Public: live / incremental inference ─────────────────────────────────

    def predict_current(self, new_obs: pd.DataFrame) -> RegimeState:
        """Process one new bar using the cached alpha (O(n_states²) per call).

        Requires ``predict_regime_filtered`` to have been called first on the
        historical window so that the alpha cache is populated.

        Args:
            new_obs: Single-row feature DataFrame for the latest bar.

        Returns:
            RegimeState for the current bar with updated stability tracking.
        """
        self._check_fitted()

        if self._cached_log_alpha is None:
            return self.predict_regime_filtered(new_obs)[-1]

        X = new_obs.values.astype(np.float64)
        if X.ndim == 1:
            X = X[None, :]

        log_emiss = self._compute_log_emissions(X)[0]
        log_T = np.log(self._model.transmat_ + 1e-300)

        log_pred = logsumexp(self._cached_log_alpha[:, None] + log_T, axis=0)
        log_alpha = log_pred + log_emiss
        log_alpha -= logsumexp(log_alpha)
        self._cached_log_alpha = log_alpha

        probs = np.exp(log_alpha)
        raw_s = int(np.argmax(probs))

        self._update_live_state(raw_s)

        label = self._state_to_label[raw_s]
        confirmed_label = (
            self._state_to_label[self._confirmed_raw_state]
            if self._confirmed_raw_state is not None
            else label
        )
        is_confirmed = self._consecutive_bars >= self.config.get("stability_bars", 3)
        in_transition = raw_s != (self._confirmed_raw_state or raw_s)
        flickering = self.is_flickering()

        if flickering:
            scale = 0.5
        elif in_transition:
            scale = 0.75
        else:
            scale = 1.0

        return RegimeState(
            label=label,
            state_id=raw_s,
            probability=float(probs[raw_s]),
            state_probabilities=probs.copy(),
            timestamp=_to_timestamp(new_obs.index[-1]),
            consecutive_bars=self._consecutive_bars,
            is_confirmed=is_confirmed,
            confirmed_label=confirmed_label,
            in_transition=in_transition,
            size_scale=scale,
        )

    # ── Public: state queries ─────────────────────────────────────────────────

    def get_regime_stability(self) -> int:
        """Consecutive bars the current raw state has been active."""
        return self._consecutive_bars

    def get_transition_matrix(self) -> np.ndarray:
        """Learned state-transition matrix, shape (n_states, n_states)."""
        self._check_fitted()
        return self._model.transmat_.copy()

    def detect_regime_change(self) -> bool:
        """True once (and only once) per confirmed regime change.

        Resets the internal flag after returning True so repeated calls
        return False until the next actual change.
        """
        if self._change_detected:
            self._change_detected = False
            return True
        return False

    def get_regime_flicker_rate(self) -> float:
        """Number of raw-state changes in the last 20 bars."""
        h = list(self._state_history)
        if len(h) < 2:
            return 0.0
        return float(sum(1 for i in range(1, len(h)) if h[i] != h[i - 1]))

    def is_flickering(self) -> bool:
        """True if the flicker rate exceeds config['flicker_threshold']."""
        return self.get_regime_flicker_rate() > self.config.get("flicker_threshold", 4)

    def get_regime_info(self, state_id: Optional[int] = None) -> RegimeInfo:
        """Return RegimeInfo for ``state_id`` (defaults to current state)."""
        self._check_fitted()
        sid = state_id if state_id is not None else self._confirmed_raw_state
        if sid is None:
            raise RuntimeError("No current state; call predict_current first.")
        return self._regime_infos[sid]

    # ── Public: persistence ───────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Pickle model + metadata to ``path``."""
        self._check_fitted()
        payload = {
            "model": self._model,
            "n_states": self._n_states,
            "bic": self._selected_bic,
            "all_bic_scores": self._all_bic_scores,
            "training_date": self._training_date,
            "state_to_label": self._state_to_label,
            "regime_infos": self._regime_infos,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info("Model saved to %s (n_states=%d, BIC=%.2f)", p, self._n_states, self._selected_bic)

    @classmethod
    def load(cls, path: str | Path, config: dict) -> "HMMEngine":
        """Load a previously saved HMMEngine from ``path``."""
        with open(path, "rb") as f:
            d = pickle.load(f)
        engine = cls(config)
        engine._model = d["model"]
        engine._n_states = d["n_states"]
        engine._selected_bic = d["bic"]
        engine._all_bic_scores = d.get("all_bic_scores", {})
        engine._training_date = d["training_date"]
        engine._state_to_label = d["state_to_label"]
        engine._regime_infos = d["regime_infos"]
        logger.info(
            "Model loaded from %s: n_states=%d, BIC=%.2f, trained=%s",
            path, engine._n_states, engine._selected_bic, engine._training_date,
        )
        return engine

    # ── Private: model selection ──────────────────────────────────────────────

    def _select_best_model(
        self,
        X: np.ndarray,
        prev_model: Optional["hmm.GaussianHMM"] = None,
    ) -> tuple[hmm.GaussianHMM, int]:
        """Train one model per candidate state count; return lowest-BIC winner.

        For each candidate n, runs n_init random initialisations and keeps
        the run with the highest log-likelihood before computing BIC.  When
        prev_model is provided and its n_components matches the candidate n,
        seed 0 is replaced with a warm-start from the prior model's parameters
        so stable regime structure is preserved across weekly retrains.
        """
        n_init = self.config.get("n_init", 10)
        cov_type = self.config.get("covariance_type", "full")
        candidates = self.config["n_candidates"]

        best_overall_bic = np.inf
        best_overall_model: Optional[hmm.GaussianHMM] = None
        best_overall_n: Optional[int] = None
        self._all_bic_scores = {}

        for n in candidates:
            best_ll = -np.inf
            best_model_for_n: Optional[hmm.GaussianHMM] = None

            for seed in range(n_init):
                try:
                    # Seed 0 on a matching n: try warm-starting from prev model
                    if seed == 0 and prev_model is not None and prev_model.n_components == n:
                        try:
                            candidate = hmm.GaussianHMM(
                                n_components=n,
                                covariance_type=cov_type,
                                n_iter=200,
                                tol=1e-4,
                                init_params="",   # skip random init
                            )
                            candidate.startprob_ = prev_model.startprob_.copy()
                            candidate.transmat_  = prev_model.transmat_.copy()
                            candidate.means_     = prev_model.means_.copy()
                            candidate.covars_    = prev_model.covars_.copy()
                            candidate.fit(X)
                            ll = candidate.score(X)
                            if ll > best_ll:
                                best_ll = ll
                                best_model_for_n = candidate
                            logger.debug("n=%d warm-start ll=%.2f", n, ll)
                            continue
                        except Exception as exc:
                            logger.debug("n=%d warm-start failed (%s); falling back to random seed.", n, exc)

                    candidate = hmm.GaussianHMM(
                        n_components=n,
                        covariance_type=cov_type,
                        n_iter=200,
                        tol=1e-4,
                        random_state=seed,
                    )
                    candidate.fit(X)
                    ll = candidate.score(X)
                    if ll > best_ll:
                        best_ll = ll
                        best_model_for_n = candidate
                except Exception as exc:
                    logger.debug("n=%d seed=%d failed: %s", n, seed, exc)
                    continue

            if best_model_for_n is None:
                logger.warning("All initialisations failed for n_states=%d; skipping.", n)
                continue

            bic = self._compute_bic(best_model_for_n, X)
            self._all_bic_scores[n] = bic
            converged = best_model_for_n.monitor_.converged
            logger.info(
                "  n_states=%d  BIC=%.2f  log_likelihood=%.2f  "
                "converged=%s  iters=%d",
                n, bic, best_ll, converged, best_model_for_n.monitor_.iter,
            )

            if bic < best_overall_bic:
                best_overall_bic = bic
                best_overall_model = best_model_for_n
                best_overall_n = n

        if best_overall_model is None:
            raise RuntimeError("HMM training failed for all candidate state counts.")

        all_scores_str = ", ".join(
            f"n={k}: {v:.2f}{'*' if k == best_overall_n else ''}"
            for k, v in sorted(self._all_bic_scores.items())
        )
        logger.info("BIC scores: %s  →  selected n_states=%d", all_scores_str, best_overall_n)
        return best_overall_model, best_overall_n  # type: ignore[return-value]

    # ── Private: regime labelling ─────────────────────────────────────────────

    def _map_states_to_regimes(self, X: np.ndarray) -> None:
        """Sort raw HMM states by expected return and assign human-readable labels.

        Labels are sorted by mean of z-scored log_return_1 (ascending).
        The strategy layer performs its own volatility-based sort independently.
        """
        labels = REGIME_LABELS[self._n_states]
        means = self._model.means_           # (n_states, n_features)

        return_col = min(FEAT_LOG_RETURN_1, means.shape[1] - 1)
        vol_col    = min(FEAT_REALIZED_VOL, means.shape[1] - 1)

        # Ascending sort by expected return → index 0 = lowest (CRASH/BEAR)
        sorted_indices = np.argsort(means[:, return_col])

        self._state_to_label = {}
        self._regime_infos   = {}

        for rank, raw_state in enumerate(sorted_indices):
            raw_state = int(raw_state)
            label = labels[rank]
            strategy, max_lev, max_pos, min_conf = _LABEL_META.get(
                label, ("MODERATE", 1.0, 0.15, 0.65)
            )
            info = RegimeInfo(
                regime_id=raw_state,
                regime_name=label,
                expected_return=float(means[raw_state, return_col]),
                expected_volatility=float(means[raw_state, vol_col]),
                recommended_strategy_type=strategy,
                max_leverage_allowed=max_lev,
                max_position_size_pct=max_pos,
                min_confidence_to_act=min_conf,
            )
            self._state_to_label[raw_state] = label
            self._regime_infos[raw_state] = info
            logger.info(
                "  State %d → %-12s  E[return]=%.3f  E[vol]=%.3f  strategy=%s",
                raw_state, label,
                info.expected_return, info.expected_volatility,
                info.recommended_strategy_type,
            )

    # ── Private: forward algorithm ────────────────────────────────────────────

    def _forward_algorithm(self, X: np.ndarray) -> np.ndarray:
        """Causal forward pass: log P(state_t | obs_1:t) for all t.

        Works entirely in log-space to avoid floating-point underflow.
        Each step depends only on the previous alpha and the current
        observation — no future data is ever accessed.

        Args:
            X: Feature matrix, shape (n_obs, n_features).

        Returns:
            log_alphas: shape (n_obs, n_states), each row is a normalised
                        log-probability vector (logsumexp = 0).
        """
        n_obs = len(X)
        n_states = self._model.n_components
        log_T = np.log(self._model.transmat_ + 1e-300)      # (n_states, n_states)
        log_start = np.log(self._model.startprob_ + 1e-300)  # (n_states,)

        log_emiss = self._compute_log_emissions(X)            # (n_obs, n_states)
        log_alphas = np.empty((n_obs, n_states), dtype=np.float64)

        # t = 0
        log_alpha = log_start + log_emiss[0]
        log_alpha -= logsumexp(log_alpha)
        log_alphas[0] = log_alpha

        # t = 1 … T-1
        for t in range(1, n_obs):
            # Prediction: log sum_j alpha[j] * T[j, k]  for each k
            log_pred = logsumexp(log_alpha[:, None] + log_T, axis=0)
            # Update: weight by emission
            log_alpha = log_pred + log_emiss[t]
            log_alpha -= logsumexp(log_alpha)
            log_alphas[t] = log_alpha

        return log_alphas

    def _compute_log_emissions(self, X: np.ndarray) -> np.ndarray:
        """Log P(obs_t | state_k) for all t and k, shape (n_obs, n_states).

        Delegates to hmmlearn's internal method for numerical stability
        (Cholesky-based Gaussian log-pdf).  Falls back to scipy if needed.
        """
        try:
            return self._model._compute_log_likelihood(X)
        except Exception:
            n_states = self._model.n_components
            n_obs = len(X)
            log_e = np.zeros((n_obs, n_states), dtype=np.float64)
            for k in range(n_states):
                cov = self._model.covars_[k]
                cov_reg = cov + 1e-6 * np.eye(cov.shape[0])
                log_e[:, k] = multivariate_normal.logpdf(
                    X, mean=self._model.means_[k], cov=cov_reg
                )
            return log_e

    # ── Private: BIC ─────────────────────────────────────────────────────────

    def _compute_bic(self, model: hmm.GaussianHMM, X: np.ndarray) -> float:
        """BIC = −2 · log_likelihood + n_params · log(n_samples).

        Free parameters for GaussianHMM with full covariance:
          startprob:  n − 1
          transmat:   n · (n − 1)
          means:      n · d
          full cov:   n · d·(d+1)/2
        """
        n_samples, n_features = X.shape
        n = model.n_components
        n_params = (
            (n - 1)
            + n * (n - 1)
            + n * n_features
            + n * n_features * (n_features + 1) // 2
        )
        log_likelihood = model.score(X)  # total log-likelihood (not per-sample)
        return -2.0 * log_likelihood + n_params * np.log(n_samples)

    # ── Private: live-state management ───────────────────────────────────────

    def _update_live_state(self, raw_state: int) -> None:
        """Update consecutive-bar counter and flicker history."""
        if raw_state == self._current_raw_state:
            self._consecutive_bars += 1
        else:
            self._current_raw_state = raw_state
            self._consecutive_bars = 1

        self._state_history.append(raw_state)

        stability_n = self.config.get("stability_bars", 3)
        if self._consecutive_bars >= stability_n:
            if raw_state != self._confirmed_raw_state:
                self._prev_confirmed_raw_state = self._confirmed_raw_state
                self._confirmed_raw_state = raw_state
                self._change_detected = True
                prev_label = (
                    self._state_to_label.get(self._prev_confirmed_raw_state, "INIT")
                    if self._prev_confirmed_raw_state is not None
                    else "INIT"
                )
                logger.warning(
                    "Regime CHANGE CONFIRMED: %s → %s (probability=%.3f, bars=%d)",
                    prev_label,
                    self._state_to_label[raw_state],
                    np.exp(self._cached_log_alpha[raw_state])
                    if self._cached_log_alpha is not None
                    else 0.0,
                    self._consecutive_bars,
                )
            else:
                logger.debug(
                    "Regime STABLE: %s (bars=%d)",
                    self._state_to_label[raw_state],
                    self._consecutive_bars,
                )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _check_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError("HMMEngine is not fitted; call fit() first.")


def _to_timestamp(idx_val) -> pd.Timestamp:
    """Safely convert any index value to pd.Timestamp."""
    if isinstance(idx_val, pd.Timestamp):
        return idx_val
    return pd.Timestamp(idx_val)
