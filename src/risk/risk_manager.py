"""
Risk Management Engine
=========================
Fixed-fractional, volatility-adjusted position sizing: risk a fixed %
of current equity per trade, where the per-share risk is defined by an
ATR-based stop distance (a wider ATR / more volatile stock => a wider
stop => automatically fewer shares for the same dollar risk).

Kept independent of the backtesting loop so it's directly unit-
testable (see tests/test_risk_manager.py) and reusable by a future
live-trading loop, not just the backtester.

Created by Het Suthar
"""
from dataclasses import dataclass


@dataclass
class SizingResult:
    shares: float
    entry_price: float
    stop_price: float
    take_profit_price: float


class RiskManager:
    def __init__(self, risk_cfg):
        self.cfg = risk_cfg

    def size_position(
        self,
        equity: float,
        price: float,
        atr: float,
        cash_available: float,
        slippage_pct: float = 0.0,
        commission_pct: float = 0.0,
    ) -> SizingResult:
        """
        equity          -- current portfolio value, used for the risk
                            budget (NOT the initial capital -- sizing
                            should shrink after a drawdown)
        price            -- current close (or trigger price)
        atr              -- current Average True Range, defines the
                            stop distance
        cash_available   -- cash on hand right now, a hard ceiling
        """
        cfg = self.cfg
        fill_price = price * (1 + slippage_pct)
        stop_distance = cfg.atr_stop_multiplier * atr

        if stop_distance <= 0 or fill_price <= 0:
            return SizingResult(0.0, fill_price, fill_price, fill_price)

        dollar_risk = equity * cfg.risk_per_trade_pct
        size_by_risk = dollar_risk / stop_distance
        size_by_cap = (cfg.max_position_pct * equity) / price
        size_by_cash = cash_available / (fill_price * (1 + commission_pct))

        shares = max(0.0, min(size_by_risk, size_by_cap, size_by_cash))
        stop_price = fill_price - stop_distance
        take_profit_price = fill_price + cfg.take_profit_rr * stop_distance
        return SizingResult(shares, fill_price, stop_price, take_profit_price)
