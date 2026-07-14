"""
AlgoTrader -- End-to-End Pipeline Runner
===========================================
    [ Data Pipeline ] -> [ Feature Engineering / ML Engine ] -> [ Backtester ] -> [ Risk & Execution Engine ]

Run from the command line:
    python main.py

Or launch the interactive GUI instead:
    streamlit run app.py

Edit config.py to change the ticker, date range, model, and risk
parameters used below -- nothing in this file needs to change for a
different experiment. `run_pipeline()` also accepts a `cfg` argument
directly (that's how app.py drives it from the sidebar controls).

Created by Het Suthar
"""
import os
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CONFIG
from src.data.loader import load_ohlcv
from src.data.preprocessor import clean_ohlcv, add_returns
from src.features.indicators import add_all_indicators
from src.features.ml_features import build_feature_matrix
from src.models.ml_model import walk_forward_predict, feature_importance
from src.strategy.signals import sma_crossover_signal, ml_probability_signal
from src.backtester.engine import Backtester
from src.backtester.metrics import summarize


@dataclass
class PipelineResult:
    equity: pd.Series
    trades: pd.DataFrame
    stats: dict
    price_data: pd.DataFrame                  # with_indicators -- Close + every indicator, for charting
    strategy_label: str
    top_features: Optional[pd.Series] = None  # ML strategy only
    fold_metrics: Optional[pd.DataFrame] = None  # ML strategy only
    equity_fig: Optional[object] = None       # matplotlib Figure, for GUI rendering
    trades_fig: Optional[object] = None       # matplotlib Figure, for GUI rendering


def run_pipeline(cfg=None, verbose: bool = True, save_outputs: bool = True) -> PipelineResult:
    cfg = cfg if cfg is not None else CONFIG

    def log(msg=""):
        if verbose:
            print(msg)

    log("=" * 72)
    log(" ALGOTRADER -- Algorithmic Trading Bot")
    log(" Created by Het Suthar")
    log("=" * 72)

    # ---------------- 1. Data Pipeline ----------------
    log("\n[1/4] Data Pipeline")
    raw = load_ohlcv(cfg.data.ticker, cfg.data.start_date, cfg.data.end_date, cfg.data.interval)
    clean = clean_ohlcv(raw)
    clean = add_returns(clean)
    log(f"      {len(clean)} clean bars | {clean.index.min().date()} -> {clean.index.max().date()}")

    # ---------------- 2. Feature Engineering / Strategy Engine ----------------
    log("\n[2/4] Feature Engineering & Signal Generation")
    with_indicators = add_all_indicators(clean, cfg.features)

    top_features = None
    fold_metrics = None

    if cfg.backtest.strategy == "ml":
        model_df, feature_cols = build_feature_matrix(with_indicators, cfg.features)
        X, y = model_df[feature_cols], model_df["Label"]
        log(f"      Feature matrix: {X.shape[0]} rows x {X.shape[1]} features")

        oos_proba, fold_metrics, last_model, _ = walk_forward_predict(X, y, cfg.model)
        log("      Walk-forward validation (out-of-sample, per fold):")
        if verbose:
            print(fold_metrics.to_string(index=False, formatters={
                "accuracy": "{:.3f}".format, "precision": "{:.3f}".format,
                "recall": "{:.3f}".format, "roc_auc": "{:.3f}".format,
            }))
        log(f"      Mean OOS accuracy: {fold_metrics['accuracy'].mean():.3f} | "
            f"Mean OOS ROC-AUC: {fold_metrics['roc_auc'].mean():.3f}")

        top_features = feature_importance(last_model, feature_cols)
        if not top_features.empty and verbose:
            log("      Top 5 features (most recent fold's model):")
            print(top_features.head(5).to_string())

        raw_signal = ml_probability_signal(oos_proba, cfg.backtest.ml_long_threshold)
        strategy_label = f"ML ({cfg.model.model_type})"
    else:
        fast_p, slow_p = min(cfg.features.sma_periods), max(cfg.features.sma_periods)
        raw_signal = sma_crossover_signal(with_indicators, fast_p, slow_p)
        strategy_label = "Technical (SMA crossover)"

    # Decide with information available at the close of bar t, act starting
    # at bar t + 1 -- this one line is what keeps the backtest honest.
    signal = raw_signal.shift(1).fillna(0)

    # ---------------- 3 & 4. Backtester + Risk/Execution Engine ----------------
    log(f"\n[3/4] Backtesting -- strategy: {strategy_label}")
    bt = Backtester(with_indicators, signal, cfg.backtest, cfg.risk)
    equity, trades = bt.run()
    log(f"      Simulated {len(equity)} bars, {len(trades)} broker fills.")

    log("\n[4/4] Performance Summary")
    stats = summarize(equity, trades)
    if verbose:
        for k, v in stats.items():
            print(f"      {k:22s}: {v:,.4f}" if isinstance(v, float) else f"      {k:22s}: {v}")

    # ---------------- Save / build outputs ----------------
    save_path_equity = save_path_trades = None
    if save_outputs:
        os.makedirs("outputs", exist_ok=True)
        equity.to_csv("outputs/equity_curve.csv")
        trades.to_csv("outputs/trade_log.csv", index=False)
        if top_features is not None and not top_features.empty:
            top_features.to_csv("outputs/feature_importance.csv", header=["importance"])
        save_path_equity = "outputs/equity_curve.png"
        save_path_trades = "outputs/trade_signals.png"
        log("\nSaved to outputs/: equity_curve.png, trade_signals.png, equity_curve.csv, trade_log.csv")

    equity_fig = _plot_equity_and_drawdown(equity, cfg, save_path_equity)
    trades_fig = _plot_trade_signals(with_indicators, trades, cfg, save_path_trades)

    return PipelineResult(
        equity=equity, trades=trades, stats=stats, price_data=with_indicators,
        strategy_label=strategy_label, top_features=top_features, fold_metrics=fold_metrics,
        equity_fig=equity_fig, trades_fig=trades_fig,
    )


def _plot_equity_and_drawdown(equity, cfg, save_path=None):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    axes[0].plot(equity.index, equity.values, color="#1f77b4", label="Strategy Equity")
    axes[0].axhline(cfg.backtest.initial_capital, color="gray", linestyle="--", linewidth=1, label="Initial Capital")
    axes[0].set_title(f"{cfg.data.ticker} -- Equity Curve ({cfg.backtest.strategy.upper()} strategy)")
    axes[0].set_ylabel("Portfolio Value ($)")
    axes[0].legend()

    running_max = equity.cummax()
    drawdown = (equity / running_max - 1) * 100
    axes[1].fill_between(drawdown.index, drawdown.values, 0, color="#d62728", alpha=0.4)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def _plot_trade_signals(with_indicators, trades, cfg, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(with_indicators.index, with_indicators["Close"], color="#444444", linewidth=1, label="Close Price")
    if not trades.empty:
        buys = trades[trades["side"] == "buy"]
        sells = trades[trades["side"] == "sell"]
        ax.scatter(buys["date"], buys["price"], marker="^", color="green", s=60, zorder=5, label="Buy")
        ax.scatter(sells["date"], sells["price"], marker="v", color="red", s=60, zorder=5, label="Sell")
    ax.set_title(f"{cfg.data.ticker} -- Trade Signals")
    ax.set_ylabel("Price ($)")
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


if __name__ == "__main__":
    run_pipeline()
