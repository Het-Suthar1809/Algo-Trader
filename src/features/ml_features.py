"""
Feature Engineering -- ML Feature Matrix & Labels
====================================================
Builds the (X, y) matrix the ML engine trains on.

LOOK-AHEAD BIAS GUARD: every column in X is computed strictly from
information available AT OR BEFORE row t (lagged returns, rolling
indicators). The label is a FORWARD-looking column built with a
NEGATIVE shift, so it lives at row t but describes what happens at
t + horizon -- never the other way around. Getting this shift
direction backwards is one of the most common -- and most dangerous,
because it makes backtests look artificially great -- bugs in ML
trading systems.

Created by Het Suthar
"""
import pandas as pd

FEATURE_COLUMNS_BASE = ["RSI", "MACD", "MACD_Signal", "MACD_Hist", "BB_Bandwidth", "BB_PctB", "ATR"]


def add_lagged_returns(df: pd.DataFrame, lags) -> pd.DataFrame:
    out = df.copy()
    for lag in lags:
        out[f"Return_Lag_{lag}"] = out["Return"].shift(lag)
    return out


def add_volume_features(df: pd.DataFrame, period: int = 20) -> pd.DataFrame:
    out = df.copy()
    out["Volume_Change"] = out["Volume"].pct_change()
    out["Volume_SMA_Ratio"] = out["Volume"] / out["Volume"].rolling(period, min_periods=period).mean()
    return out


def build_labels(df: pd.DataFrame, horizon: int = 1) -> pd.Series:
    """1 if Close[t + horizon] > Close[t], else 0 -- the FUTURE outcome we want to predict."""
    future_close = df["Close"].shift(-horizon)
    return (future_close > df["Close"]).astype(int).rename("Label")


def build_feature_matrix(df: pd.DataFrame, cfg):
    """
    Returns (model_df, feature_cols). model_df has already had rows
    with any NaN feature OR NaN label dropped -- i.e. the warm-up
    period (rolling indicators not yet full) at the start, and the
    last `horizon` rows at the end (their future outcome doesn't exist
    yet), are both excluded.
    """
    out = df.copy()
    out = add_lagged_returns(out, cfg.lag_periods)
    out = add_volume_features(out)

    sma_cols = [f"SMA_{p}" for p in cfg.sma_periods]
    dist_cols = []
    for c in sma_cols:
        dist_col = f"{c}_Dist"
        out[dist_col] = (out["Close"] - out[c]) / out[c]
        dist_cols.append(dist_col)

    lag_cols = [f"Return_Lag_{lag}" for lag in cfg.lag_periods]
    feature_cols = FEATURE_COLUMNS_BASE + lag_cols + ["Volume_Change", "Volume_SMA_Ratio"] + dist_cols

    out["Label"] = build_labels(out, cfg.prediction_horizon)

    model_df = out[feature_cols + ["Label"]].dropna()
    return model_df, feature_cols
