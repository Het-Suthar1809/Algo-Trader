"""
Data Pipeline -- Acquisition
=============================
Fetches historical OHLCV (Open, High, Low, Close, Volume) data from
Yahoo Finance via `yfinance`, with `auto_adjust=True` so splits and
dividends are already baked into the price series -- that's what the
"adjusting for stock splits/dividends" requirement really comes down
to: Yahoo does the adjustment, we just have to remember to ask for it.

If the live download fails for ANY reason (no internet connection,
Yahoo rate limiting, an invalid ticker, yfinance not being installed,
etc.) this module transparently falls back to a synthetic-but-realistic
OHLCV generator so the rest of the pipeline -- and this whole demo --
always has something to run on.

Created by Het Suthar
"""
import numpy as np
import pandas as pd


def fetch_yfinance_data(ticker: str, start: str, end: str, interval: str = "1d") -> pd.DataFrame:
    """Downloads adjusted OHLCV data for `ticker` between `start` and `end`."""
    import yfinance as yf

    df = yf.download(ticker, start=start, end=end, interval=interval, auto_adjust=True, progress=False)

    if df is None or df.empty:
        raise ValueError(f"No data returned for ticker '{ticker}' between {start} and {end}.")

    # Some yfinance versions return MultiIndex columns (Ticker, Field)
    # even for a single symbol -- flatten down to plain OHLCV columns.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    df.index.name = "Date"
    return df[["Open", "High", "Low", "Close", "Volume"]]


def generate_synthetic_data(
    ticker: str = "SYNTH",
    start: str = "2018-01-01",
    end: str = "2024-12-31",
    start_price: float = 100.0,
    annual_drift: float = 0.08,
    annual_vol: float = 0.28,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates a daily OHLCV series via Geometric Brownian Motion with a
    simple mean-reverting volatility process layered on top, so the
    series has realistic volatility clustering / drawdowns instead of a
    perfectly smooth random walk. Deterministic given `seed`, so
    backtests on synthetic data are reproducible.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, end=end)
    n = len(dates)
    if n == 0:
        raise ValueError("Date range produced zero business days.")

    dt = 1 / 252
    vol = np.empty(n)
    vol[0] = annual_vol
    for t in range(1, n):
        shock = rng.normal(0, 0.02)
        vol[t] = np.clip(0.95 * vol[t - 1] + 0.05 * annual_vol + shock, 0.10, 0.80)

    drift = (annual_drift - 0.5 * vol ** 2) * dt
    shocks = rng.normal(0, 1, n) * vol * np.sqrt(dt)
    close = start_price * np.exp(np.cumsum(drift + shocks))

    intraday_scale = close * vol * np.sqrt(dt)
    open_ = np.empty(n)
    open_[0] = start_price
    open_[1:] = close[:-1] * (1 + rng.normal(0, 0.0015, n - 1))
    high = np.maximum(open_, close) + np.abs(rng.normal(0, 1, n)) * intraday_scale * 0.6
    low = np.minimum(open_, close) - np.abs(rng.normal(0, 1, n)) * intraday_scale * 0.6
    volume = rng.lognormal(mean=15.5, sigma=0.5, size=n).astype(int)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )
    df.index.name = "Date"
    return df


def load_ohlcv(ticker: str, start: str, end: str, interval: str = "1d", allow_fallback: bool = True) -> pd.DataFrame:
    """Tries Yahoo Finance first, falls back to synthetic data on any failure."""
    try:
        df = fetch_yfinance_data(ticker, start, end, interval)
        print(f"[data.loader] Downloaded {len(df)} live bars for {ticker} from Yahoo Finance.")
        return df
    except Exception as exc:
        if not allow_fallback:
            raise
        print(f"[data.loader] Live download unavailable ({type(exc).__name__}: {exc}).")
        print(f"[data.loader] Falling back to synthetic OHLCV data for '{ticker}' so the pipeline can still run.")
        return generate_synthetic_data(ticker=ticker, start=start, end=end)
