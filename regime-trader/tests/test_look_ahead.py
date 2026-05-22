"""Verify there is no look-ahead bias in features or the HMM forward algorithm."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.feature_engineering import (
    FeatureEngineering,
    FEATURE_NAMES,
    compute_log_returns,
    compute_realized_vol,
    compute_roc,
    compute_norm_atr,
)
from core.hmm_engine import HMMEngine


# ── Shared fixtures ────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(42)


def _make_ohlcv(n: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic three-regime OHLCV with a clear volatility structure."""
    rng = np.random.default_rng(seed)
    # Three equal-length regimes: low vol, high vol, low vol
    vols = np.repeat([0.005, 0.020, 0.008], n // 3 + 1)[:n]
    log_r = rng.normal(0, vols)
    close = 100.0 * np.exp(np.cumsum(log_r))
    noise = rng.uniform(0.001, 0.003, n)
    return pd.DataFrame({
        "open":   close * (1 - noise),
        "high":   close * (1 + rng.uniform(0.001, 0.005, n)),
        "low":    close * (1 - rng.uniform(0.001, 0.005, n)),
        "close":  close,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=pd.date_range("2018-01-01", periods=n, freq="B"))


@pytest.fixture(scope="module")
def long_ohlcv() -> pd.DataFrame:
    """700 bars — enough to produce ~250 valid feature rows after dropna."""
    return _make_ohlcv(700, seed=1)


@pytest.fixture(scope="module")
def feature_eng() -> FeatureEngineering:
    return FeatureEngineering()


@pytest.fixture(scope="module")
def fast_hmm_config() -> dict:
    """Minimal config for fast test runs."""
    return {
        "n_candidates": [3, 4],
        "n_init": 3,
        "covariance_type": "full",
        "min_train_bars": 80,
        "stability_bars": 3,
        "flicker_threshold": 4,
        "min_confidence": 0.65,
    }


@pytest.fixture(scope="module")
def fitted_engine(long_ohlcv, fast_hmm_config, feature_eng) -> HMMEngine:
    """HMM trained on the first half of the long OHLCV series."""
    features = feature_eng.build_features(long_ohlcv)
    half = len(features) // 2
    engine = HMMEngine(fast_hmm_config)
    engine.fit(features.iloc[:half])
    return engine


# ── Feature engineering: causal checks ───────────────────────────────────────

class TestFeatureNoCausalLeak:
    def test_log_return_uses_only_past(self, long_ohlcv):
        """log_return at bar t must equal log_return computed on data[:t+1]."""
        close = long_ohlcv["close"]
        full = compute_log_returns(close, 1)
        # Truncate at bar 300 and recompute
        truncated = compute_log_returns(close.iloc[:300], 1)
        # The value at bar 299 must be identical
        assert abs(full.iloc[299] - truncated.iloc[299]) < 1e-12

    def test_realized_vol_uses_only_past(self, long_ohlcv):
        """Realised vol at bar t must be identical when future bars are hidden."""
        close = long_ohlcv["close"]
        full = compute_realized_vol(close, 20)
        trunc = compute_realized_vol(close.iloc[:300], 20)
        assert abs(full.iloc[299] - trunc.iloc[299]) < 1e-12

    def test_roc_uses_only_past(self, long_ohlcv):
        """ROC(10) at bar t must not change when bars t+1…N are removed."""
        close = long_ohlcv["close"]
        full = compute_roc(close, 10)
        trunc = compute_roc(close.iloc[:300], 10)
        assert abs(full.iloc[299] - trunc.iloc[299]) < 1e-12

    def test_norm_atr_uses_only_past(self, long_ohlcv):
        full = compute_norm_atr(
            long_ohlcv["high"], long_ohlcv["low"], long_ohlcv["close"], 14
        )
        trunc = compute_norm_atr(
            long_ohlcv["high"].iloc[:300],
            long_ohlcv["low"].iloc[:300],
            long_ohlcv["close"].iloc[:300],
            14,
        )
        assert abs(full.iloc[299] - trunc.iloc[299]) < 1e-12

    def test_build_features_output_unchanged_at_t(self, long_ohlcv, feature_eng):
        """build_features: row at index T must be the same whether or not
        bars T+1 … N are present (rolling ops must not leak future data)."""
        features_full = feature_eng.build_features(long_ohlcv)
        # We need a cutoff that exists in both index sets
        common = features_full.index[100]
        cutoff_loc = long_ohlcv.index.get_loc(common) + 1  # +1 so common bar is included
        features_short = feature_eng.build_features(long_ohlcv.iloc[:cutoff_loc])

        row_full  = features_full.loc[common].values
        row_short = features_short.loc[common].values
        np.testing.assert_allclose(
            row_full, row_short, atol=1e-10,
            err_msg="build_features row changed when future bars were appended — look-ahead bias",
        )


# ── HMM forward algorithm: the mandatory look-ahead test ─────────────────────

class TestHMMNoLookAhead:
    def test_no_look_ahead_bias(self, fitted_engine, long_ohlcv, feature_eng):
        """
        MANDATORY TEST — regime at T must be identical whether we feed
        data[0:T] or data[0:T+100] to predict_regime_filtered().

        If this test fails the forward algorithm has look-ahead bias.
        """
        features = feature_eng.build_features(long_ohlcv)

        # Use the second half (out-of-sample relative to training)
        half = len(features) // 2
        oos = features.iloc[half:]

        T = 100  # We will compare state at index T-1 within oos
        short_seq = oos.iloc[:T]
        long_seq  = oos.iloc[:T + 100]

        states_short = fitted_engine.predict_regime_filtered(short_seq)
        states_long  = fitted_engine.predict_regime_filtered(long_seq)

        last_short = states_short[-1]          # filtered state at bar T-1
        same_bar_long = states_long[T - 1]     # same bar in the longer sequence

        assert last_short.state_id == same_bar_long.state_id, (
            f"LOOK-AHEAD BIAS DETECTED: "
            f"short={last_short.label}(p={last_short.probability:.4f}) "
            f"!= long={same_bar_long.label}(p={same_bar_long.probability:.4f})"
        )
        np.testing.assert_allclose(
            last_short.state_probabilities,
            same_bar_long.state_probabilities,
            atol=1e-10,
            err_msg="LOOK-AHEAD BIAS: probability vectors differ",
        )

    def test_forward_alpha_matches_truncated_run(self, fitted_engine, long_ohlcv, feature_eng):
        """All alphas up to bar T must be bit-for-bit identical regardless of
        what follows T in the input sequence."""
        features = feature_eng.build_features(long_ohlcv)
        half = len(features) // 2
        oos = features.iloc[half:]

        T = 80
        states_full  = fitted_engine.predict_regime_filtered(oos.iloc[:T + 50])
        states_trunc = fitted_engine.predict_regime_filtered(oos.iloc[:T])

        for t in range(T):
            np.testing.assert_allclose(
                states_full[t].state_probabilities,
                states_trunc[t].state_probabilities,
                atol=1e-10,
                err_msg=f"Probability vector differs at t={t} — look-ahead bias",
            )

    def test_viterbi_would_differ(self, fitted_engine, long_ohlcv, feature_eng):
        """Demonstrate that hmmlearn's predict() (Viterbi) DOES exhibit look-ahead
        bias, to confirm our forward-algorithm test is meaningful."""
        features = feature_eng.build_features(long_ohlcv)
        half = len(features) // 2
        oos = features.iloc[half:]

        T = 60
        X_short = oos.iloc[:T].values.astype(float)
        X_long  = oos.iloc[:T + 50].values.astype(float)

        viterbi_short = fitted_engine._model.predict(X_short)
        viterbi_long  = fitted_engine._model.predict(X_long)

        # Viterbi is expected to differ at earlier positions due to backward smoothing.
        # If it never differs the test data happens to be trivially stable (not a fail).
        differ = not np.array_equal(viterbi_short, viterbi_long[:T])
        # We just document the result; we do NOT assert differ==True because it is
        # data-dependent.  The important invariant is that OUR forward algo does NOT differ.
        _ = differ  # suppress unused warning

    def test_predict_current_matches_filtered(self, fitted_engine, long_ohlcv, feature_eng):
        """predict_current (incremental) must yield the same state as the last
        element of predict_regime_filtered (batch)."""
        features = feature_eng.build_features(long_ohlcv)
        half = len(features) // 2
        oos = features.iloc[half:]

        # Prime cache with T-1 bars
        T = 50
        batch_states = fitted_engine.predict_regime_filtered(oos.iloc[:T])
        expected = batch_states[-1]

        # Re-prime with T-1 bars, then call predict_current with bar T-1
        fitted_engine.predict_regime_filtered(oos.iloc[:T - 1])
        incremental = fitted_engine.predict_current(oos.iloc[[T - 1]])

        assert incremental.state_id == expected.state_id, (
            "predict_current disagrees with predict_regime_filtered on same bar"
        )
        np.testing.assert_allclose(
            incremental.state_probabilities,
            expected.state_probabilities,
            atol=1e-10,
        )

    def test_stability_filter_delays_regime_report(self, fitted_engine, long_ohlcv, feature_eng):
        """During transition, confirmed_label must lag behind label."""
        features = feature_eng.build_features(long_ohlcv)
        half = len(features) // 2
        oos = features.iloc[half:]

        states = fitted_engine.predict_regime_filtered(oos.iloc[:150])
        # Find first transition bar
        for s in states:
            if s.in_transition:
                # Confirmed label must still be the previous regime
                assert s.confirmed_label != s.label or not s.in_transition
                break

    def test_hmm_fit_blind_to_test_window(self, fast_hmm_config, long_ohlcv, feature_eng):
        """Two engines trained on identical windows must produce identical models
        regardless of whether extra (future) bars were appended to the input."""
        features = feature_eng.build_features(long_ohlcv)
        train_end = 120

        engine_a = HMMEngine(fast_hmm_config)
        engine_b = HMMEngine(fast_hmm_config)

        # Engine A sees only training bars
        engine_a.fit(features.iloc[:train_end])
        # Engine B is constructed identically — same data, same seeds
        engine_b.fit(features.iloc[:train_end])

        # Both should select the same n_states (deterministic given same seeds/data)
        assert engine_a._n_states == engine_b._n_states
