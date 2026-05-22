"""Feature construction for HMM inputs and strategy filters."""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── Column-index constants (order must match build_features() output) ─────────
FEAT_LOG_RETURN_1  = 0
FEAT_LOG_RETURN_5  = 1
FEAT_LOG_RETURN_20 = 2
FEAT_REALIZED_VOL  = 3
FEAT_VOL_RATIO     = 4
FEAT_VOLUME_NORM   = 5
FEAT_VOLUME_TREND  = 6
FEAT_ADX           = 7
FEAT_SMA50_SLOPE   = 8
FEAT_RSI_ZSCORE    = 9
FEAT_DIST_200SMA   = 10
FEAT_ROC_10        = 11
FEAT_ROC_20        = 12
FEAT_NORM_ATR      = 13

FEATURE_NAMES: list[str] = [
    "log_return_1", "log_return_5", "log_return_20",
    "realized_vol", "vol_ratio",
    "volume_norm", "volume_trend",
    "adx_14", "sma50_slope",
    "rsi_zscore", "dist_200sma",
    "roc_10", "roc_20",
    "norm_atr",
]

ZSCORE_LOOKBACK = 252


# ── Pure functions ─────────────────────────────────────────────────────────────

def rolling_zscore(series: pd.Series, window: int = ZSCORE_LOOKBACK) -> pd.Series:
    """(x - rolling_mean) / rolling_std over ``window`` bars."""
    roll = series.rolling(window, min_periods=max(window // 2, 2))
    std = roll.std().replace(0.0, np.nan)
    return (series - roll.mean()) / std


def compute_log_returns(close: pd.Series, window: int = 1) -> pd.Series:
    return np.log(close / close.shift(window))


def compute_realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    """Annualised realised vol: rolling std of log returns × √252."""
    return np.log(close / close.shift(1)).rolling(window).std() * np.sqrt(252)


def compute_vol_ratio(close: pd.Series, short: int = 5, long_w: int = 20) -> pd.Series:
    lr = np.log(close / close.shift(1))
    short_vol = lr.rolling(short).std()
    long_vol = lr.rolling(long_w).std().replace(0.0, np.nan)
    return short_vol / long_vol


def compute_volume_norm(volume: pd.Series, window: int = 50) -> pd.Series:
    """Z-score of volume vs ``window``-period rolling mean."""
    roll = volume.rolling(window, min_periods=window // 2)
    return (volume - roll.mean()) / roll.std().replace(0.0, np.nan)


def _rolling_slope(series: pd.Series, window: int) -> pd.Series:
    """OLS slope over a rolling ``window`` (vectorised via linear algebra)."""
    t = np.arange(window, dtype=float)
    t_dev = t - t.mean()
    denom = float((t_dev ** 2).sum())

    def _slope(y: np.ndarray) -> float:
        if np.any(np.isnan(y)):
            return np.nan
        return float(np.dot(t_dev, y - y.mean()) / denom)

    return series.rolling(window).apply(_slope, raw=True)


def compute_volume_trend(volume: pd.Series, sma_window: int = 10, slope_window: int = 10) -> pd.Series:
    """Normalised slope of ``sma_window``-period volume SMA."""
    sma = volume.rolling(sma_window, min_periods=sma_window // 2).mean()
    slope = _rolling_slope(sma, slope_window)
    denom = sma.rolling(slope_window).mean().replace(0.0, np.nan)
    return slope / denom


def compute_adx(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    """Average Directional Index (Wilder EWM, alpha = 1/window)."""
    alpha = 1.0 / window

    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)

    up = high.diff()
    dn = -low.diff()

    plus_dm  = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=high.index)

    kw = dict(alpha=alpha, adjust=False)
    atr_s     = tr.ewm(**kw).mean()
    plus_di   = 100.0 * plus_dm.ewm(**kw).mean()  / atr_s.replace(0.0, np.nan)
    minus_di  = 100.0 * minus_dm.ewm(**kw).mean() / atr_s.replace(0.0, np.nan)

    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(**kw).mean()


def compute_sma_slope(close: pd.Series, sma_window: int = 50, slope_window: int = 10) -> pd.Series:
    """Normalised slope of the ``sma_window``-period SMA."""
    sma = close.rolling(sma_window, min_periods=sma_window // 2).mean()
    slope = _rolling_slope(sma, slope_window)
    denom = sma.rolling(slope_window).mean().replace(0.0, np.nan)
    return slope / denom


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    alpha = 1.0 / window
    avg_gain = delta.clip(lower=0).ewm(alpha=alpha, adjust=False).mean()
    avg_loss = (-delta).clip(lower=0).ewm(alpha=alpha, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def compute_rsi_zscore(
    close: pd.Series, rsi_window: int = 14, zscore_window: int = ZSCORE_LOOKBACK
) -> pd.Series:
    return rolling_zscore(compute_rsi(close, rsi_window), zscore_window)


def compute_dist_from_sma(close: pd.Series, sma_window: int = 200) -> pd.Series:
    """(close − SMA) / close."""
    sma = close.rolling(sma_window, min_periods=sma_window // 2).mean()
    return (close - sma) / close


def compute_roc(close: pd.Series, window: int = 10) -> pd.Series:
    return close.pct_change(window)


def compute_norm_atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    """ATR / close (Wilder EWM)."""
    tr = pd.concat([
        high - low,
        (high - close.shift(1)).abs(),
        (low  - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / window, adjust=False).mean() / close


# ── Class wrapper ──────────────────────────────────────────────────────────────

class FeatureEngineering:
    """Transforms raw OHLCV bars into the standardised feature matrix for HMMEngine.

    Column order in the output matches the FEAT_* index constants above.
    All features are z-scored with a 252-bar rolling lookback so that the
    HMM sees a stationary input regardless of the raw price level.
    """

    def build_features(self, ohlcv: pd.DataFrame) -> pd.DataFrame:
        """Compute and rolling-z-score all 14 features from an OHLCV DataFrame.

        Args:
            ohlcv: DataFrame with [open, high, low, close, volume] columns,
                   sorted ascending by timestamp.

        Returns:
            DataFrame whose columns match FEATURE_NAMES; NaN rows are dropped.
            Column positions match the FEAT_* index constants.
        """
        c = ohlcv["close"]
        h = ohlcv["high"]
        lo = ohlcv["low"]
        v = ohlcv["volume"]

        raw = pd.DataFrame({
            "log_return_1":  compute_log_returns(c, 1),
            "log_return_5":  compute_log_returns(c, 5),
            "log_return_20": compute_log_returns(c, 20),
            "realized_vol":  compute_realized_vol(c, 20),
            "vol_ratio":     compute_vol_ratio(c, 5, 20),
            "volume_norm":   compute_volume_norm(v, 50),
            "volume_trend":  compute_volume_trend(v, 10, 10),
            "adx_14":        compute_adx(h, lo, c, 14),
            "sma50_slope":   compute_sma_slope(c, 50, 10),
            "rsi_zscore":    compute_rsi_zscore(c, 14, ZSCORE_LOOKBACK),
            "dist_200sma":   compute_dist_from_sma(c, 200),
            "roc_10":        compute_roc(c, 10),
            "roc_20":        compute_roc(c, 20),
            "norm_atr":      compute_norm_atr(h, lo, c, 14),
        }, index=ohlcv.index)[FEATURE_NAMES]  # enforce column order

        # Final standardisation pass over all features
        standardised = raw.apply(lambda col: rolling_zscore(col, ZSCORE_LOOKBACK))
        return standardised.dropna()

    def build_multi_asset_features(
        self, bars: dict[str, pd.DataFrame]
    ) -> pd.DataFrame:
        """Aggregate per-symbol features into a portfolio-level feature matrix.

        Returns cross-sectional mean of each feature plus cross-sectional
        dispersion (std), giving 28 columns total.
        """
        per_symbol = {sym: self.build_features(df) for sym, df in bars.items()}

        common_idx = per_symbol[next(iter(per_symbol))].index
        for df in per_symbol.values():
            common_idx = common_idx.intersection(df.index)

        aligned = [df.loc[common_idx] for df in per_symbol.values()]
        stacked = pd.concat(aligned, axis=0, keys=list(bars.keys()))

        means = stacked.groupby(level=1).mean()
        dispersion = stacked.groupby(level=1).std()
        dispersion.columns = [f"{c}_disp" for c in dispersion.columns]

        return pd.concat([means, dispersion], axis=1).dropna()

    # ── Legacy aliases matching original skeleton ──────────────────────────────

    def log_returns(self, close: pd.Series, window: int = 1) -> pd.Series:
        return compute_log_returns(close, window)

    def realised_vol(self, close: pd.Series, window: int = 20) -> pd.Series:
        return compute_realized_vol(close, window)

    def atr(
        self, high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
    ) -> pd.Series:
        return compute_norm_atr(high, low, close, window) * close  # un-normalised ATR

    def volume_zscore(self, volume: pd.Series, window: int = 20) -> pd.Series:
        return compute_volume_norm(volume, window)
