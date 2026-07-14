"""
Data Pipeline -- Cleaning & Preparation
=========================================
Takes raw OHLCV data and makes it safe to build features on:
  - de-duplicates and sorts the timestamp index (out-of-order or
    duplicate bars are a common, sneaky source of look-ahead bugs)
  - forward-fills short gaps (a missing bar or two from a vendor
    hiccup) but CAPS how far it will fill, so a real multi-day outage
    doesn't get silently papered over with stale prices
  - sanity-checks the OHLC relationships (High >= Open/Close >= Low)
  - drops rows with non-positive prices, which occasionally creep into
    free data feeds

Created by Het Suthar
"""
import numpy as np
import pandas as pd


def clean_ohlcv(df: pd.DataFrame, max_ffill_days: int = 3) -> pd.DataFrame:
    df = df.copy()

    df = df[~df.index.duplicated(keep="first")]
    df = df.sort_index()

    df = df.dropna(how="all")
    price_cols = ["Open", "High", "Low", "Close"]
    df[price_cols] = df[price_cols].ffill(limit=max_ffill_days)
    df["Volume"] = df["Volume"].fillna(0)
    df = df.dropna(subset=price_cols)

    # Fix minor floating-point OHLC violations rather than trusting bad data blindly.
    df["High"] = df[["High", "Open", "Close"]].max(axis=1)
    df["Low"] = df[["Low", "Open", "Close"]].min(axis=1)

    df = df[(df[price_cols] > 0).all(axis=1)]
    df["Volume"] = df["Volume"].clip(lower=0)

    return df


def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Return"] = df["Close"].pct_change()
    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))
    return df


def train_test_split_time_series(df: pd.DataFrame, test_size: float = 0.2):
    """
    Chronological split -- NEVER shuffle time-series data before
    splitting. Everything in `train` strictly precedes everything in
    `test`, which is the whole point.
    """
    split_idx = int(len(df) * (1 - test_size))
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
