"""Unit tests for src/risk/risk_manager.py"""
from src.risk.risk_manager import RiskManager
from config import RiskConfig


def test_position_size_respects_risk_budget():
    cfg = RiskConfig(risk_per_trade_pct=0.01, atr_stop_multiplier=2.0, max_position_pct=1.0, take_profit_rr=2.0)
    rm = RiskManager(cfg)
    result = rm.size_position(equity=100_000, price=50.0, atr=1.0, cash_available=100_000)
    # dollar risk = 100_000 * 0.01 = 1_000; stop distance = 2 * 1.0 = 2.0 -> shares = 500
    assert abs(result.shares - 500) < 1e-6
    max_loss_if_stopped = result.shares * (result.entry_price - result.stop_price)
    assert max_loss_if_stopped <= 100_000 * 0.01 + 1e-6


def test_position_size_capped_by_max_position_pct():
    cfg = RiskConfig(risk_per_trade_pct=0.5, atr_stop_multiplier=1.0, max_position_pct=0.1, take_profit_rr=2.0)
    rm = RiskManager(cfg)
    result = rm.size_position(equity=100_000, price=100.0, atr=0.5, cash_available=100_000)
    assert result.shares * result.entry_price <= 100_000 * 0.1 + 1e-6


def test_position_size_capped_by_available_cash():
    cfg = RiskConfig(risk_per_trade_pct=1.0, atr_stop_multiplier=0.01, max_position_pct=1.0, take_profit_rr=2.0)
    rm = RiskManager(cfg)
    result = rm.size_position(equity=100_000, price=100.0, atr=0.5, cash_available=500.0)
    assert result.shares * result.entry_price <= 500.0 + 1e-6


def test_zero_atr_returns_no_position():
    rm = RiskManager(RiskConfig())
    result = rm.size_position(equity=100_000, price=100.0, atr=0.0, cash_available=100_000)
    assert result.shares == 0.0


def test_take_profit_is_beyond_stop_by_the_configured_reward_multiple():
    cfg = RiskConfig(risk_per_trade_pct=0.01, atr_stop_multiplier=2.0, max_position_pct=1.0, take_profit_rr=3.0)
    rm = RiskManager(cfg)
    result = rm.size_position(equity=100_000, price=100.0, atr=1.0, cash_available=100_000)
    risk_distance = result.entry_price - result.stop_price
    reward_distance = result.take_profit_price - result.entry_price
    assert abs(reward_distance - 3.0 * risk_distance) < 1e-6
