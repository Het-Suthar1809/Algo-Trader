"""
Backtesting Engine
=====================
Walks the price series bar-by-bar (an event-driven style loop, rather
than a single vectorized pass) so that:
  - stop-losses / take-profits can be checked against each day's
    intrabar High/Low, not just the close
  - position sizing reacts to the CURRENT equity, not just the
    starting capital -- both of which are awkward to express correctly
    in a purely vectorized backtest

Internally routes every buy/sell through `PaperBroker` (Execution
Engine) and every sizing decision through `RiskManager` (Risk Engine),
so this class is really just the glue that wires the Data/Signal ->
Risk -> Execution pipeline together bar by bar.

Created by Het Suthar
"""
import numpy as np
import pandas as pd

from src.risk.risk_manager import RiskManager
from src.execution.broker import PaperBroker


class Backtester:
    REQUIRED_COLUMNS = ["Open", "High", "Low", "Close", "ATR"]

    def __init__(self, df: pd.DataFrame, signal: pd.Series, backtest_cfg, risk_cfg):
        data = df.join(signal.rename("Signal"), how="inner")
        self.data = data.dropna(subset=self.REQUIRED_COLUMNS + ["Signal"])
        if self.data.empty:
            raise ValueError(
                "No overlapping, non-NaN rows between price data and signal -- check that "
                "indicators have warmed up and the signal index aligns with the price index."
            )
        self.cfg = backtest_cfg
        self.risk_manager = RiskManager(risk_cfg)
        self.broker = PaperBroker(starting_cash=backtest_cfg.initial_capital)

    def run(self):
        cfg = self.cfg
        broker = self.broker
        stop_price = take_profit_price = None
        equity_curve = []
        trade_log = []

        for date, row in self.data.iterrows():
            price_close = row["Close"]

            # ---- 1. Manage any open position first (stop / target / signal exit) ----
            if broker.position.shares > 0:
                exit_reason, exit_price = None, None
                if row["Low"] <= stop_price:
                    exit_reason, exit_price = "stop_loss", stop_price
                elif row["High"] >= take_profit_price:
                    exit_reason, exit_price = "take_profit", take_profit_price
                elif row["Signal"] <= 0:
                    exit_reason, exit_price = "signal_exit", price_close

                if exit_reason:
                    fill_price = exit_price * (1 - cfg.slippage_pct)
                    shares_before = broker.position.shares
                    entry_price = broker.position.entry_price
                    broker.sell(fill_price, shares_before, cfg.commission_pct)
                    net_exit = fill_price * (1 - cfg.commission_pct)
                    pnl = shares_before * (net_exit - entry_price)
                    trade_log.append({
                        "date": date, "reason": exit_reason, "side": "sell",
                        "shares": shares_before, "price": fill_price, "pnl": pnl,
                    })
                    stop_price = take_profit_price = None

            # ---- 2. Consider a new entry if flat ----
            if broker.position.shares == 0 and row["Signal"] == 1:
                sizing = self.risk_manager.size_position(
                    equity=broker.equity(price_close),
                    price=price_close,
                    atr=row["ATR"],
                    cash_available=broker.cash,
                    slippage_pct=cfg.slippage_pct,
                    commission_pct=cfg.commission_pct,
                )
                if sizing.shares > 0:
                    broker.buy(sizing.entry_price, sizing.shares, cfg.commission_pct)
                    stop_price = sizing.stop_price
                    take_profit_price = sizing.take_profit_price
                    trade_log.append({
                        "date": date, "reason": "entry", "side": "buy",
                        "shares": sizing.shares, "price": sizing.entry_price, "pnl": np.nan,
                    })

            equity_curve.append(broker.equity(price_close))

        equity = pd.Series(equity_curve, index=self.data.index, name="Equity")
        trades = pd.DataFrame(trade_log)
        return equity, trades
