"""
Execution Engine -- Optional Real-Time WebSocket Listener
=============================================================
A reference implementation for streaming live quotes over Alpaca's
WebSocket API (via `alpaca-py`'s `StockDataStream`), for when you're
ready to move from backtesting to live paper trading. NOT used by the
backtester or main.py -- entirely optional, and only runs if you
install `alpaca-py` and supply your own free paper-trading keys.

Run directly with:
    python -m src.execution.stream

Created by Het Suthar
"""
import os


def run_live_quote_stream(symbols=("AAPL",)):
    try:
        from alpaca.data.live import StockDataStream
    except ImportError as exc:
        raise ImportError("alpaca-py is not installed. Run: pip install alpaca-py") from exc

    api_key = os.getenv("ALPACA_API_KEY")
    secret_key = os.getenv("ALPACA_SECRET_KEY")
    if not api_key or not secret_key:
        raise EnvironmentError("Set ALPACA_API_KEY / ALPACA_SECRET_KEY (see .env.example) before streaming.")

    stream = StockDataStream(api_key, secret_key)

    async def on_quote(quote):
        print(f"[stream] {quote.symbol}  bid={quote.bid_price}  ask={quote.ask_price}  ts={quote.timestamp}")

    stream.subscribe_quotes(on_quote, *symbols)

    print(f"[stream] Listening for live quotes on {symbols}... (Ctrl+C to stop)")
    stream.run()


if __name__ == "__main__":
    run_live_quote_stream()
