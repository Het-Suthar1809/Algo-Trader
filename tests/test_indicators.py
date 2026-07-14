"""Unit tests for src/features/indicators.py"""
import numpy as np
import pandas as pd

from src.features.indicators import sma, ema, rsi, macd, bollinger_bands, atr


def _sample_series(n=100, seed=0):
    rng = np.random.default_rng(seed)
    return pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))


def test_sma_matches_manual_mean():
    s = pd.Series([1, 2, 3, 4, 5])
    result = sma(s, 3)
    assert np.isclose(result.iloc[2], 2.0)
    assert np.isclose(result.iloc[4], 4.0)
    assert result.iloc[:2].isna().all()


def test_ema_reacts_faster_than_sma_to_a_shock():
    s = pd.concat([pd.Series([100.0] * 30), pd.Series([120.0] * 30)], ignore_index=True)
    e = ema(s, 10).iloc[35]
    m = sma(s, 10).iloc[35]
    assert e > m  # EMA weighs the recent jump more heavily


def test_rsi_bounds():
    s = _sample_series()
    valid = rsi(s, 14).dropna()
    assert (valid >= 0).all() and (valid <= 100).all()


def test_rsi_extreme_trends():
    up = pd.Series(np.arange(1, 50, dtype=float))
    assert rsi(up, 14).iloc[-1] > 90
    down = pd.Series(np.arange(50, 1, -1, dtype=float))
    assert rsi(down, 14).iloc[-1] < 10


def test_macd_histogram_equals_macd_minus_signal():
    out = macd(_sample_series(), 12, 26, 9)
    diff = (out["MACD"] - out["MACD_Signal"]).dropna()
    hist = out["MACD_Hist"].dropna()
    assert np.allclose(diff, hist)


def test_bollinger_band_ordering():
    bb = bollinger_bands(_sample_series(), 20, 2.0).dropna()
    assert (bb["BB_Upper"] >= bb["BB_Mid"]).all()
    assert (bb["BB_Mid"] >= bb["BB_Lower"]).all()


def test_atr_is_non_negative():
    close = _sample_series()
    high, low = close + 1, close - 1
    a = atr(high, low, close, 14).dropna()
    assert (a >= 0).all()
