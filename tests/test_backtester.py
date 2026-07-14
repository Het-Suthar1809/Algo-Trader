"""Unit tests for src/backtester/engine.py"""
import numpy as np
import pandas as pd

from src.backtester.engine import Backtester
from config import BacktestConfig, RiskConfig


def _constant_atr_df(close, dates):
    return pd.DataFrame({
        "Open": close, "High": close + 0.5, "Low": close - 0.5,
        "Close": close, "Volume": 1_000_000, "ATR": 1.0,
    }, index=dates)


def test_backtest_runs_and_returns_aligned_equity_curve():
    n = 60
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 100.0 + np.arange(n) * 0.5
    df = _constant_atr_df(close, dates)
    signal = pd.Series(1, index=dates)  # always want to be long
    bt = Backtester(df, signal, BacktestConfig(initial_capital=10_000), RiskConfig())
    equity, trades = bt.run()
    assert len(equity) == len(df)
    assert equity.iloc[-1] > 0
    assert not trades.empty


def test_backtest_no_trades_when_signal_always_flat():
    n = 60
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 100.0 + np.arange(n) * 0.5
    df = _constant_atr_df(close, dates)
    signal = pd.Series(0, index=dates)
    bt = Backtester(df, signal, BacktestConfig(initial_capital=10_000), RiskConfig())
    equity, trades = bt.run()
    assert (equity == 10_000).all()
    assert trades.empty


def test_stop_loss_caps_the_loss_to_the_risk_budget():
    n = 30
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = np.full(n, 100.0)
    close[10:] = 80.0  # a sudden gap down right after entry
    df = _constant_atr_df(close, dates)
    signal = pd.Series(1, index=dates)
    risk_cfg = RiskConfig(risk_per_trade_pct=0.01, atr_stop_multiplier=2.0, max_position_pct=1.0, take_profit_rr=3.0)
    bt_cfg = BacktestConfig(initial_capital=100_000, commission_pct=0.0, slippage_pct=0.0)
    bt = Backtester(df, signal, bt_cfg, risk_cfg)
    equity, trades = bt.run()
    stop_trades = trades[trades["reason"] == "stop_loss"]
    assert not stop_trades.empty
    # Frictionless + exact ATR stop -> the loss should equal exactly the
    # configured 1% risk budget ($1,000 on $100,000 equity).
    assert abs(stop_trades["pnl"].min() - (-1000.0)) < 1e-6


def test_commission_and_slippage_reduce_returns_versus_frictionless():
    n = 40
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 100.0 + np.arange(n) * 0.5
    df = _constant_atr_df(close, dates)
    signal = pd.Series(1, index=dates)

    cheap = Backtester(df, signal, BacktestConfig(initial_capital=10_000, commission_pct=0, slippage_pct=0), RiskConfig())
    costly = Backtester(df, signal, BacktestConfig(initial_capital=10_000, commission_pct=0.01, slippage_pct=0.01), RiskConfig())

    equity_cheap, _ = cheap.run()
    equity_costly, _ = costly.run()
    assert equity_costly.iloc[-1] <= equity_cheap.iloc[-1]
