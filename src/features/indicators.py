"""
Feature Engineering -- Technical Indicators
=============================================
Manual pandas/numpy implementations of the "quant/technical" side of
signal generation: RSI, MACD, Bollinger Bands, ATR, and simple/
exponential moving averages.

Implemented from scratch (rather than pulled from `ta` / `pandas-ta`)
so the math is fully transparent and there's no third-party version
compatibility risk when you `pip install -r requirements.txt` on a
different machine. The function signatures mirror what you'd get from
those libraries, so swapping one in later is a drop-in change if you
ever want it.

Created by Het Suthar
"""
import numpy as np
import pandas as pd


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period, min_periods=period).mean()


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False, min_periods=period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_val = 100 - (100 / (1 + rs))

    # When avg_loss is exactly 0 (a strict uptrend within the lookback
    # window), RS is undefined by division -- but RSI has a well-defined
    # limit: 100 if there were any gains, 50 (neutral) if the price didn't
    # move at all during the window.
    zero_loss_mask = avg_loss == 0
    rsi_val = rsi_val.mask(zero_loss_mask, np.where(avg_gain > 0, 100.0, 50.0))

    return rsi_val.fillna(50)  # neutral during the warm-up period (avg_gain/avg_loss still NaN)


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({"MACD": macd_line, "MACD_Signal": signal_line, "MACD_Hist": histogram})


def bollinger_bands(close: pd.Series, period: int = 20, num_std: float = 2.0) -> pd.DataFrame:
    mid = sma(close, period)
    std = close.rolling(window=period, min_periods=period).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return pd.DataFrame({
        "BB_Mid": mid,
        "BB_Upper": upper,
        "BB_Lower": lower,
        "BB_Bandwidth": (upper - lower) / mid,
        "BB_PctB": (close - lower) / (upper - lower),
    })


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    true_range = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return true_range.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()


def add_all_indicators(df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Adds every indicator the strategy/ML engine relies on. `cfg` is a FeatureConfig."""
    out = df.copy()
    out["RSI"] = rsi(out["Close"], cfg.rsi_period)
    out = out.join(macd(out["Close"], cfg.macd_fast, cfg.macd_slow, cfg.macd_signal))
    out = out.join(bollinger_bands(out["Close"], cfg.bb_period, cfg.bb_std))
    out["ATR"] = atr(out["High"], out["Low"], out["Close"], cfg.atr_period)
    for p in cfg.sma_periods:
        out[f"SMA_{p}"] = sma(out["Close"], p)
    return out
