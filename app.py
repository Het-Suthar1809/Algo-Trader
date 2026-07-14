"""
AlgoTrader -- Interactive GUI
================================
A browser-based dashboard wrapped around the exact same 4 pipelines
`python main.py` runs from the command line -- same data loader, same
feature engineering, same walk-forward ML validation, same backtester.
Nothing about the underlying logic changes; this file only adds a UI
on top of `run_pipeline()`.

Run with:
    streamlit run app.py

Then open the URL it prints (usually http://localhost:8501) in your
browser. Adjust ticker / dates / strategy / risk parameters in the
sidebar and click "Run Backtest".

Created by Het Suthar
"""
import copy

import pandas as pd
import streamlit as st

from config import CONFIG
from main import run_pipeline

st.set_page_config(page_title="AlgoTrader", page_icon="\U0001F4C8", layout="wide")

st.title("\U0001F4C8 AlgoTrader")
st.caption("Algorithmic Trading Bot -- Created by Het Suthar")

# ---------------------------------------------------------------- Sidebar
with st.sidebar:
    st.header("Configuration")

    ticker = st.text_input("Ticker", value=CONFIG.data.ticker)
    c1, c2 = st.columns(2)
    start_date = c1.text_input("Start date", value=CONFIG.data.start_date)
    end_date = c2.text_input("End date", value=CONFIG.data.end_date)

    strategy = st.selectbox(
        "Strategy", options=["ml", "technical"],
        index=0 if CONFIG.backtest.strategy == "ml" else 1,
        format_func=lambda s: "Machine Learning (XGBoost/RandomForest)" if s == "ml" else "Technical (SMA crossover)",
    )
    model_type = st.selectbox(
        "ML model", options=["xgboost", "random_forest"],
        disabled=(strategy != "ml"),
        help="Only used when strategy = Machine Learning. Falls back to RandomForest automatically if xgboost isn't installed.",
    )

    st.subheader("Risk Management")
    risk_pct = st.slider("Risk per trade (%)", 0.1, 5.0, CONFIG.risk.risk_per_trade_pct * 100, 0.1) / 100
    atr_mult = st.slider("ATR stop-loss multiplier", 0.5, 5.0, CONFIG.risk.atr_stop_multiplier, 0.1)
    max_pos_pct = st.slider("Max position size (%)", 5, 100, int(CONFIG.risk.max_position_pct * 100), 5) / 100
    take_profit_rr = st.slider("Take-profit reward:risk", 0.5, 5.0, CONFIG.risk.take_profit_rr, 0.1)

    st.subheader("Backtest")
    initial_capital = st.number_input("Initial capital ($)", value=CONFIG.backtest.initial_capital, step=1000.0)
    commission_pct = st.number_input("Commission (%)", value=CONFIG.backtest.commission_pct * 100, step=0.01) / 100
    slippage_pct = st.number_input("Slippage (%)", value=CONFIG.backtest.slippage_pct * 100, step=0.01) / 100

    run_clicked = st.button("\u25B6 Run Backtest", type="primary", use_container_width=True)

# ---------------------------------------------------------------- Run pipeline
if run_clicked:
    cfg = copy.deepcopy(CONFIG)
    cfg.data.ticker = ticker.strip().upper()
    cfg.data.start_date = start_date
    cfg.data.end_date = end_date
    cfg.backtest.strategy = strategy
    cfg.model.model_type = model_type
    cfg.risk.risk_per_trade_pct = risk_pct
    cfg.risk.atr_stop_multiplier = atr_mult
    cfg.risk.max_position_pct = max_pos_pct
    cfg.risk.take_profit_rr = take_profit_rr
    cfg.backtest.initial_capital = initial_capital
    cfg.backtest.commission_pct = commission_pct
    cfg.backtest.slippage_pct = slippage_pct

    with st.spinner(f"Running the {strategy.upper()} pipeline on {cfg.data.ticker}..."):
        try:
            result = run_pipeline(cfg, verbose=False, save_outputs=True)
            st.session_state["result"] = result
            st.session_state["cfg"] = cfg
            st.session_state["error"] = None
        except Exception as exc:  # noqa: BLE001 -- surface any pipeline error in the UI instead of crashing it
            st.session_state["error"] = str(exc)

# ---------------------------------------------------------------- Empty / error states
if st.session_state.get("error"):
    st.error(f"Pipeline failed: {st.session_state['error']}")

if "result" not in st.session_state:
    st.info("Set your parameters in the sidebar and click **Run Backtest** to get started.")
    st.stop()

# ---------------------------------------------------------------- Results
result = st.session_state["result"]
cfg = st.session_state["cfg"]
stats = result.stats

st.subheader(f"{cfg.data.ticker} \u2014 {result.strategy_label}")

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Total Return", f"{stats['Total Return']:.2%}")
k2.metric("CAGR", f"{stats['CAGR']:.2%}" if pd.notna(stats["CAGR"]) else "N/A")
k3.metric("Sharpe Ratio", f"{stats['Sharpe Ratio']:.2f}" if pd.notna(stats["Sharpe Ratio"]) else "N/A")
k4.metric("Max Drawdown", f"{stats['Max Drawdown']:.2%}")
k5.metric("Win Rate", f"{stats['Win Rate']:.1%}" if pd.notna(stats["Win Rate"]) else "N/A")
k6.metric("Trades", stats["Number of Trades"])

tab1, tab2, tab3, tab4 = st.tabs(["Equity Curve", "Trade Signals", "Trade Log", "Model Diagnostics"])

with tab1:
    st.pyplot(result.equity_fig, use_container_width=True)

with tab2:
    st.pyplot(result.trades_fig, use_container_width=True)

with tab3:
    if result.trades.empty:
        st.write("No trades were taken with this configuration.")
    else:
        st.dataframe(result.trades, use_container_width=True, hide_index=True)
        st.download_button(
            "Download trade log (CSV)",
            result.trades.to_csv(index=False),
            file_name=f"{cfg.data.ticker}_trade_log.csv",
            mime="text/csv",
        )

with tab4:
    if result.fold_metrics is not None:
        st.write("**Walk-forward validation** (out-of-sample, per fold) -- consistent numbers across folds is a "
                 "good sign; wild swings suggest the model isn't generalizing.")
        st.dataframe(result.fold_metrics, use_container_width=True, hide_index=True)
        st.caption(
            f"Mean OOS accuracy: {result.fold_metrics['accuracy'].mean():.3f}  |  "
            f"Mean OOS ROC-AUC: {result.fold_metrics['roc_auc'].mean():.3f}"
        )
        if result.top_features is not None and not result.top_features.empty:
            st.write("**Feature importance** (most recently trained fold's model)")
            st.bar_chart(result.top_features.head(10))
    else:
        st.write("Model diagnostics are only available for the Machine Learning strategy.")

st.divider()
st.caption(
    "Educational / portfolio project -- not financial advice. Backtested results, especially on the "
    "synthetic offline fallback data, are not a promise of real-market performance."
)
