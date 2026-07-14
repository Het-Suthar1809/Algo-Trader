"""
Backtesting Engine -- Performance Metrics
============================================
Total Return, CAGR, Sharpe Ratio, Sortino Ratio, Max Drawdown, Win
Rate, and Profit Factor, computed directly from an equity curve and
trade log produced by `Backtester.run()`.

Created by Het Suthar
"""
import numpy as np
import pandas as pd


def daily_returns(equity: pd.Series) -> pd.Series:
    return equity.pct_change().dropna()


def total_return(equity: pd.Series) -> float:
    return equity.iloc[-1] / equity.iloc[0] - 1


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    years = len(equity) / periods_per_year
    if years <= 0 or equity.iloc[0] <= 0:
        return np.nan
    return (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1


def sharpe_ratio(equity: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    rets = daily_returns(equity)
    excess = rets - risk_free_rate / periods_per_year
    if len(excess) == 0 or excess.std() == 0:
        return np.nan
    return float(np.sqrt(periods_per_year) * excess.mean() / excess.std())


def sortino_ratio(equity: pd.Series, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    rets = daily_returns(equity)
    excess = rets - risk_free_rate / periods_per_year
    downside = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return np.nan
    return float(np.sqrt(periods_per_year) * excess.mean() / downside.std())


def max_drawdown(equity: pd.Series):
    running_max = equity.cummax()
    drawdown = equity / running_max - 1
    trough_idx = drawdown.idxmin()
    mdd = drawdown.min()
    peak_idx = equity.loc[:trough_idx].idxmax()
    return float(mdd), peak_idx, trough_idx


def win_rate(trades: pd.DataFrame) -> float:
    if trades.empty or "pnl" not in trades:
        return np.nan
    closed = trades.dropna(subset=["pnl"])
    return float((closed["pnl"] > 0).mean()) if len(closed) else np.nan


def profit_factor(trades: pd.DataFrame) -> float:
    if trades.empty or "pnl" not in trades:
        return np.nan
    closed = trades.dropna(subset=["pnl"])
    if closed.empty:
        return np.nan
    gross_profit = closed.loc[closed["pnl"] > 0, "pnl"].sum()
    gross_loss = -closed.loc[closed["pnl"] < 0, "pnl"].sum()
    if gross_loss == 0:
        return np.inf if gross_profit > 0 else np.nan
    return float(gross_profit / gross_loss)


def summarize(equity: pd.Series, trades: pd.DataFrame) -> dict:
    mdd, peak_idx, trough_idx = max_drawdown(equity)
    closed_trades = trades[trades["reason"] != "entry"] if not trades.empty else trades
    return {
        "Total Return": total_return(equity),
        "CAGR": cagr(equity),
        "Sharpe Ratio": sharpe_ratio(equity),
        "Sortino Ratio": sortino_ratio(equity),
        "Max Drawdown": mdd,
        "Max Drawdown Peak": peak_idx,
        "Max Drawdown Trough": trough_idx,
        "Win Rate": win_rate(trades),
        "Profit Factor": profit_factor(trades),
        "Number of Trades": len(closed_trades),
    }
