"""
Central configuration for AlgoTrader.

Edit the values below to change the ticker, date range, model choice,
and risk parameters used across the whole pipeline. Everything else in
the codebase reads from this file rather than hard-coding values, so
this is the one place you need to touch to run a different experiment.

Created by Het Suthar
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class DataConfig:
    ticker: str = "AAPL"
    start_date: str = "2018-01-01"
    end_date: str = "2024-12-31"
    interval: str = "1d"


@dataclass
class FeatureConfig:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    atr_period: int = 14
    sma_periods: List[int] = field(default_factory=lambda: [10, 20, 50])
    lag_periods: List[int] = field(default_factory=lambda: [1, 2, 3, 5, 10])
    prediction_horizon: int = 1  # predict direction N bars ahead


@dataclass
class ModelConfig:
    model_type: str = "xgboost"     # "xgboost" or "random_forest"
    n_splits: int = 5               # walk-forward folds (TimeSeriesSplit)
    random_state: int = 42


@dataclass
class BacktestConfig:
    initial_capital: float = 100_000.0
    commission_pct: float = 0.001   # 0.1% per trade, each side
    slippage_pct: float = 0.0005    # 0.05% per trade, each side
    strategy: str = "ml"            # "ml" or "technical" (SMA crossover)
    ml_long_threshold: float = 0.55  # min predicted P(up) to go long


@dataclass
class RiskConfig:
    risk_per_trade_pct: float = 0.01   # risk 1% of current equity per trade
    atr_stop_multiplier: float = 2.0   # stop-loss = entry price - 2 x ATR
    max_position_pct: float = 0.25     # never allocate > 25% of equity to one position
    take_profit_rr: float = 2.0        # take-profit at 2x the risk (reward:risk) distance


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)


CONFIG = Config()
