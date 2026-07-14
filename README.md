# AlgoTrader — Algorithmic Trading Bot

**Created by Het Suthar**

An end-to-end algorithmic trading system that combines quantitative technical
analysis, machine-learning signal generation, an event-driven backtesting
engine, and a risk-managed execution layer — built to demonstrate the same
engineering discipline a production trading system needs: clean streaming/
time-series data handling, strict risk constraints, and defenses against the
classic ML pitfalls of look-ahead bias, data leakage, and overfitting.

> ⚠️ **Disclaimer**: This is an educational / portfolio project. The example
> numbers in this README come from a demo run on synthetic data and are
> **not** a promise of future or real-market performance. Nothing here is
> financial advice — don't trade real money on this without a lot more
> testing, risk review, and your own due diligence.

## Architecture

```
[ Data Pipeline ] ---> [ Feature Engineering / ML Engine ] ---> [ Backtester ] ---> [ Risk & Execution Engine ]
```

Each stage is a separate, independently testable Python package under `src/`:

| Pipeline | Package | What it does |
|---|---|---|
| 1. Data | `src/data/` | Pulls OHLCV data from Yahoo Finance (`yfinance`), cleans it, handles missing bars, adjusts for splits/dividends |
| 2. Features / Strategy | `src/features/`, `src/strategy/`, `src/models/` | Computes RSI/MACD/Bollinger/ATR, builds an ML feature matrix, trains an XGBoost/RandomForest classifier with walk-forward validation, and turns either into a long/flat signal |
| 3. Backtester | `src/backtester/` | Event-driven bar-by-bar simulation with commissions, slippage, and full performance metrics |
| 4. Risk & Execution | `src/risk/`, `src/execution/` | ATR-based position sizing (risk ~1% of equity per trade), hard stop-losses, and a broker abstraction (simulated `PaperBroker` + optional `AlpacaBroker` / WebSocket streaming) |

## Guarding Against Look-Ahead Bias & Overfitting

This is the part of the project most worth walking an interviewer through:

- **Chronological splits only.** `train_test_split_time_series()` never shuffles;
  everything in `train` strictly precedes everything in `test`.
- **Walk-forward (not random K-fold) cross-validation.** `walk_forward_predict()`
  uses `sklearn.model_selection.TimeSeriesSplit`, so the model is only ever
  trained on the past relative to whatever it's predicting.
- **Scalers are fit on the training fold only**, then applied to validation —
  never the reverse.
- **Labels are shift(-horizon), features are shift(+lag).** The label at row
  `t` describes the *future* (`Close[t+horizon] > Close[t]`); every feature at
  row `t` uses only information available at or before `t`. Mixing up that
  sign is one of the most common — and most dangerous, because it makes
  backtests look artificially great — bugs in ML trading systems.
- **Signals are shifted forward one more bar before backtesting**
  (`raw_signal.shift(1)`), so a decision made using information available at
  the close of bar `t` is only ever acted on starting at bar `t + 1`.
- **Out-of-sample predictions are stitched together across folds**, so the
  backtest runs on genuinely unseen predictions across most of the dataset
  instead of sacrificing 80% of the history to a single train/test split.
- **Sanity check that actually caught something:** on the bundled synthetic
  (near-random-walk) data, the ML model's out-of-sample accuracy comes out
  to ~49% — statistically indistinguishable from a coin flip. That's exactly
  what a leakage-free pipeline *should* show on data with no real learnable
  structure. If you ever see suspiciously high accuracy on a strategy like
  this, it's a strong signal to go hunting for a leakage bug before you trust it.

## Getting Started

### 1. Unzip and open in VS Code
```bash
unzip algo-trading-bot.zip
cd algo-trading-bot
code .
```

### 2. Create a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the bot

**Option A -- command line:**
```bash
python main.py
```
This runs all four pipelines end to end on **AAPL, 2018–2024 daily bars** by
default. If you're offline (or Yahoo Finance rate-limits you), it
automatically falls back to a synthetic-but-realistic price series so the
demo still runs — you'll see a message in the console either way. Results
are written to `outputs/`: `equity_curve.png`, `trade_signals.png`,
`equity_curve.csv`, `trade_log.csv`, and (for the ML strategy)
`feature_importance.csv`.

**Option B -- interactive GUI (recommended if you just want to explore it):**
```bash
streamlit run app.py
```
This opens a dashboard in your browser (usually `http://localhost:8501`).
From the sidebar you can change the ticker, date range, strategy, and every
risk parameter, then click **Run Backtest** to see the equity curve, trade
signals, trade log, and (for the ML strategy) walk-forward validation and
feature importance update live — no need to touch `config.py` or restart
anything. It's the exact same pipeline as `main.py`, just with a UI wrapped
around `run_pipeline()`.

### 5. Run the tests
```bash
pytest tests/ -v
```
16 unit tests cover the math-critical modules: indicator correctness (RSI
bounds, MACD histogram identity, Bollinger Band ordering...), risk-based
position sizing, and backtester mechanics (stop-losses capping losses to
exactly the configured risk budget, transaction costs reducing returns, etc).

## Configuration

Everything lives in one place — `config.py` — so you never need to touch the
pipeline code to run a different experiment:

| Section | Key options |
|---|---|
| `DataConfig` | `ticker`, `start_date`, `end_date`, `interval` |
| `FeatureConfig` | indicator periods (RSI/MACD/Bollinger/ATR/SMA), lagged-return windows, prediction horizon |
| `ModelConfig` | `model_type` (`"xgboost"` / `"random_forest"`), walk-forward `n_splits` |
| `BacktestConfig` | `initial_capital`, `commission_pct`, `slippage_pct`, `strategy` (`"ml"` / `"technical"`), `ml_long_threshold` |
| `RiskConfig` | `risk_per_trade_pct`, `atr_stop_multiplier`, `max_position_pct`, `take_profit_rr` |

## Sample Output

Real console output from a demo run (`strategy = "ml"`, default config,
offline fallback data — your own run against live AAPL data will differ):

```
[2/4] Feature Engineering & Signal Generation
      Feature matrix: 1778 rows x 17 features
      Walk-forward validation (out-of-sample, per fold):
 fold  train_rows  val_rows accuracy precision recall roc_auc
    1         298       296    0.486     0.500  0.414   0.460
    2         594       296    0.493     0.511  0.458   0.489
    3         890       296    0.473     0.477  0.276   0.446
    4        1186       296    0.500     0.540  0.346   0.539
    5        1482       296    0.510     0.541  0.510   0.481
      Mean OOS accuracy: 0.493 | Mean OOS ROC-AUC: 0.483

[4/4] Performance Summary
      Total Return          : -0.0093
      CAGR                  : -0.0016
      Sharpe Ratio          : -0.0553
      Sortino Ratio         : -0.0543
      Max Drawdown          : -0.0636
      Win Rate              : 0.5087
      Profit Factor         : 1.1053
      Number of Trades      : 230
```

![Sample equity curve](docs/sample_equity_curve.png)

*(That mediocre-looking result is actually the correct outcome on synthetic
random-walk-ish data — there's no real edge to find, and a leakage-free
pipeline shouldn't find one. Run it on real market data via `yfinance` for a
more interesting result — and even then, treat backtested results with
appropriate skepticism.)*

## Known Simplifications

Being upfront about these is part of the point of a project like this:

- **Long-only.** Shorting would need margin/borrow-cost mechanics this
  project doesn't model; it's a natural extension.
- **Stops fill at the stop price.** In reality, a large overnight gap can
  blow through a stop and fill much worse — this backtester assumes the stop
  order fills exactly at the stop price, which is optimistic during gap risk.
- **Same-bar signal generation, next-bar execution.** A more conservative
  (and more realistic) variant would execute at the *next bar's open* rather
  than assuming a fill at the same close the signal was generated from.
- **Single-asset.** No portfolio-level risk (correlation, sector exposure)
  across multiple tickers yet.

## Tech Stack

| Category | Library |
|---|---|
| Data ingestion | `yfinance` |
| Data manipulation | `pandas`, `numpy` |
| Technical indicators | Hand-rolled (RSI, MACD, Bollinger Bands, ATR, SMA/EMA) — see `src/features/indicators.py` |
| Machine learning | `scikit-learn`, `xgboost` |
| Backtesting | Custom event-driven engine — see `src/backtester/engine.py` |
| Execution (optional) | `alpaca-py` (paper trading, REST + WebSocket) |
| Plotting | `matplotlib` |
| GUI | `streamlit` |
| Testing | `pytest` |

## Project Structure

```
algo-trading-bot/
├── main.py                     # Orchestrates all 4 pipelines end to end (CLI)
├── app.py                      # Interactive GUI (streamlit run app.py)
├── config.py                   # Single source of truth for every parameter
├── requirements.txt
├── .env.example                 # Alpaca keys template (optional)
├── src/
│   ├── data/                    # 1. Data Pipeline
│   │   ├── loader.py             #    yfinance + synthetic-data fallback
│   │   └── preprocessor.py       #    cleaning, missing bars, chronological split
│   ├── features/                 # 2. Feature Engineering
│   │   ├── indicators.py         #    RSI, MACD, Bollinger Bands, ATR, SMA/EMA
│   │   └── ml_features.py        #    lagged returns + labels, leakage-safe
│   ├── strategy/
│   │   └── signals.py            #    technical & ML signal generation
│   ├── models/
│   │   └── ml_model.py           #    XGBoost/RandomForest, walk-forward CV
│   ├── backtester/                # 3. Backtesting Engine
│   │   ├── engine.py             #    event-driven simulation loop
│   │   └── metrics.py            #    Sharpe, Sortino, max drawdown, etc.
│   ├── risk/                      # 4. Risk Management
│   │   └── risk_manager.py       #    ATR-based position sizing
│   └── execution/                 # 4. Execution Engine
│       ├── broker.py             #    PaperBroker (sim) + AlpacaBroker (optional)
│       └── stream.py             #    optional Alpaca WebSocket listener
├── tests/                        # pytest unit tests for the math-critical modules
└── outputs/                      # generated equity curves, trade logs, charts
```

## Roadmap / Possible Extensions

- Multi-asset portfolio allocation with correlation-aware risk budgeting
- Short-selling support with borrow-cost modeling
- LSTM / temporal CNN model as a drop-in alternative to XGBoost
- Swap the custom engine for `Backtrader` or `Backtesting.py` to cross-check results
- Hyperparameter tuning via `Optuna` with nested walk-forward validation
- Live paper trading loop wired through `AlpacaBroker` + `src/execution/stream.py`

## License

MIT — see [LICENSE](LICENSE).

---

Built by **Het Suthar** as a portfolio project spanning data engineering,
quantitative finance, and applied machine learning.
