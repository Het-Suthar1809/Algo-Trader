"""
Strategy Engine -- Signal Generation
=======================================
Converts indicators / ML probabilities into a discrete trading signal:
  1 = want to be long
  0 = want to be flat

`main.py` shifts whichever signal is produced here forward by one bar
before handing it to the backtester: a signal computed from
information available at the close of bar t is only ever ACTED ON
starting at bar t + 1. That single `.shift(1)` is what turns "using
today's indicators to trade today" (look-ahead bias) into "using
today's indicators to trade tomorrow" (valid).

Created by Het Suthar
"""
import pandas as pd


def sma_crossover_signal(df: pd.DataFrame, fast_period: int = 10, slow_period: int = 50) -> pd.Series:
    """Classic trend-following baseline: long while the fast SMA is above the slow SMA."""
    fast_col, slow_col = f"SMA_{fast_period}", f"SMA_{slow_period}"
    return (df[fast_col] > df[slow_col]).astype(int).rename("Signal")


def ml_probability_signal(proba: pd.Series, long_threshold: float = 0.55) -> pd.Series:
    """Long whenever the model's predicted P(price goes up) clears `long_threshold`."""
    return (proba > long_threshold).astype(int).rename("Signal")
