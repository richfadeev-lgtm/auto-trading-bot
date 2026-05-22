"""Tests for HMMEngine: model selection, regime labelling, stability filter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data.feature_engineering import FeatureEngineering
from core.hmm_engine import HMMEngine, RegimeInfo, RegimeState, REGIME_LABELS


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def hmm_config() -> dict:
    return {
        "n_candidates": [3, 4, 5],
        "n_init": 3,
        "covariance_type": "full",
        "min_train_bars": 80,
        "stability_bars": 3,
        "flicker_threshold": 4,
        "min_confidence": 0.65,
    }


def _make_ohlcv(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    vols = np.repeat([0.005, 0.018, 0.008], n // 3 + 1)[:n]
    log_r = rng.normal(0, vols)
    close = 100.0 * np.exp(np.cumsum(log_r))
    return pd.DataFrame({
        "open":   close * (1 - rng.uniform(0.001, 0.003, n)),
        "high":   close * (1 + rng.uniform(0.001, 0.005, n)),
        "low":    close * (1 - rng.uniform(0.001, 0.005, n)),
        "close":  close,
        "volume": rng.integers(1_000_000, 5_000_000, n).astype(float),
    }, index=pd.date_range("2018-01-01", periods=n, freq="B"))


@pytest.fixture(scope="module")
def synthetic_features(hmm_config) -> pd.DataFrame:
    ohlcv = _make_ohlcv(700, seed=42)
    fe = FeatureEngineering()
    feats = fe.build_features(ohlcv)
    assert len(feats) >= hmm_config["min_train_bars"], "fixture does not produce enough rows"
    return feats


@pytest.fixture(scope="module")
def fitted_engine(hmm_config, synthetic_features) -> HMMEngine:
    engine = HMMEngine(hmm_config)
    engine.fit(synthetic_features.iloc[:150])
    return engine


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestHMMEngine:
    def test_fit_does_not_raise(self, hmm_config, synthetic_features):
        engine = HMMEngine(hmm_config)
        engine.fit(synthetic_features.iloc[:150])

    def test_fit_requires_min_bars(self, hmm_config, synthetic_features):
        engine = HMMEngine(hmm_config)
        with pytest.raises(ValueError, match="min_train_bars"):
            engine.fit(synthetic_features.iloc[:5])

    def test_predict_returns_list_of_regime_states(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        assert isinstance(states, list)
        assert all(isinstance(s, RegimeState) for s in states)
        assert len(states) == len(synthetic_features.iloc[150:200])

    def test_state_id_in_valid_range(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        for s in states:
            assert 0 <= s.state_id < fitted_engine._n_states

    def test_probability_between_zero_and_one(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        for s in states:
            assert 0.0 <= s.probability <= 1.0

    def test_state_probabilities_sum_to_one(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        for s in states:
            np.testing.assert_allclose(s.state_probabilities.sum(), 1.0, atol=1e-6)

    def test_label_in_regime_labels(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        valid_labels = set(REGIME_LABELS[fitted_engine._n_states])
        for s in states:
            assert s.label in valid_labels

    def test_bic_selects_valid_n_states(self, fitted_engine, hmm_config):
        assert fitted_engine._n_states in hmm_config["n_candidates"]

    def test_all_bic_scores_logged(self, fitted_engine):
        """At least one BIC score must have been computed."""
        assert len(fitted_engine._all_bic_scores) >= 1

    def test_selected_bic_is_minimum(self, fitted_engine):
        """The selected n_states must correspond to the minimum BIC."""
        scores = fitted_engine._all_bic_scores
        best_n = min(scores, key=scores.__getitem__)
        assert fitted_engine._n_states == best_n

    def test_stability_unconfirmed_on_single_bar(self, fitted_engine, synthetic_features):
        """A one-bar sequence cannot be confirmed (needs stability_bars >= 3)."""
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[[150]])
        assert states[0].consecutive_bars == 1
        assert not states[0].is_confirmed

    def test_stability_confirmed_after_n_bars(self, fitted_engine, synthetic_features):
        """After stability_bars consecutive identical-state bars, is_confirmed=True."""
        stability_n = fitted_engine.config["stability_bars"]
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        confirmed_found = any(s.is_confirmed for s in states)
        # With 50 bars of data, at least one regime should be confirmed
        assert confirmed_found, "No confirmed regime found in 50-bar sequence"

    def test_size_scale_one_when_confirmed(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        for s in states:
            if s.is_confirmed and not s.in_transition:
                assert s.size_scale == 1.0

    def test_size_scale_reduced_in_transition(self, fitted_engine, synthetic_features):
        states = fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:250])
        for s in states:
            if s.in_transition and not s.is_confirmed:
                assert s.size_scale < 1.0

    def test_regime_infos_populated(self, fitted_engine):
        assert len(fitted_engine._regime_infos) == fitted_engine._n_states
        for raw_state, info in fitted_engine._regime_infos.items():
            assert isinstance(info, RegimeInfo)
            assert info.regime_name in REGIME_LABELS[fitted_engine._n_states]

    def test_regime_labels_sorted_by_return(self, fitted_engine):
        """State with lowest label index should have the lowest expected return."""
        labels = REGIME_LABELS[fitted_engine._n_states]
        returns = {}
        for raw_state, info in fitted_engine._regime_infos.items():
            rank = labels.index(info.regime_name)
            returns[rank] = info.expected_return
        sorted_returns = [returns[i] for i in sorted(returns)]
        assert sorted_returns == sorted(sorted_returns), (
            "Regime expected returns are not sorted ascending by label rank"
        )

    def test_get_transition_matrix_shape(self, fitted_engine):
        T = fitted_engine.get_transition_matrix()
        n = fitted_engine._n_states
        assert T.shape == (n, n)
        np.testing.assert_allclose(T.sum(axis=1), np.ones(n), atol=1e-6)

    def test_regime_stability_query(self, fitted_engine, synthetic_features):
        """get_regime_stability returns a non-negative integer after predict_current."""
        fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:180])
        fitted_engine.predict_current(synthetic_features.iloc[[180]])
        assert fitted_engine.get_regime_stability() >= 1

    def test_flicker_rate_non_negative(self, fitted_engine, synthetic_features):
        fitted_engine.predict_regime_filtered(synthetic_features.iloc[150:200])
        assert fitted_engine.get_regime_flicker_rate() >= 0.0

    def test_predict_unfitted_raises(self, hmm_config, synthetic_features):
        engine = HMMEngine(hmm_config)
        with pytest.raises(RuntimeError, match="not fitted"):
            engine.predict_regime_filtered(synthetic_features.iloc[:10])

    def test_save_load_roundtrip(self, fitted_engine, hmm_config, tmp_path):
        path = tmp_path / "model.pkl"
        fitted_engine.save(path)
        loaded = HMMEngine.load(path, hmm_config)
        assert loaded._n_states == fitted_engine._n_states
        assert loaded._state_to_label == fitted_engine._state_to_label
        np.testing.assert_allclose(
            loaded._model.transmat_, fitted_engine._model.transmat_, atol=1e-12
        )
