"""
Execution Engine
===================
`PaperBroker`  -- a minimal in-memory simulated broker. This is what
                  the backtester trades against; no API keys needed.

`AlpacaBroker` -- a thin wrapper around Alpaca's paper-trading API for
                  anyone who wants to point this bot at a real
                  (paper-money) account once they're happy with the
                  backtested performance. Entirely optional: nothing
                  else in this project imports it, and the `alpaca-py`
                  import is deferred so its absence never breaks the
                  backtester.

                  Built on `alpaca-py` (import namespace `alpaca.*`),
                  Alpaca's current officially-maintained Python SDK --
                  the older `alpaca-trade-api` package was only
                  maintained through 2022, so this project intentionally
                  does not depend on it. See https://docs.alpaca.markets
                  if Alpaca's SDK has moved on again since this was written.

Created by Het Suthar
"""
from dataclasses import dataclass
import os


@dataclass
class Position:
    shares: float = 0.0
    entry_price: float = 0.0


class PaperBroker:
    """A minimal in-memory broker for simulated / paper execution."""

    def __init__(self, starting_cash: float = 100_000.0):
        self.cash = starting_cash
        self.position = Position()
        self.history = []

    def buy(self, price: float, shares: float, commission_pct: float = 0.0):
        if shares <= 0:
            return
        cost = price * shares * (1 + commission_pct)
        if cost > self.cash + 1e-6:
            raise ValueError(f"Insufficient paper cash: need {cost:.2f}, have {self.cash:.2f}.")
        self.cash -= cost
        self.position = Position(shares=self.position.shares + shares, entry_price=price)
        self.history.append({"side": "buy", "shares": shares, "price": price})

    def sell(self, price: float, shares: float, commission_pct: float = 0.0):
        shares = min(shares, self.position.shares)
        if shares <= 0:
            return
        proceeds = price * shares * (1 - commission_pct)
        self.cash += proceeds
        self.position.shares -= shares
        if self.position.shares <= 1e-9:
            self.position = Position()
        self.history.append({"side": "sell", "shares": shares, "price": price})

    def equity(self, current_price: float) -> float:
        return self.cash + self.position.shares * current_price


class AlpacaBroker:
    """
    Thin wrapper around Alpaca's paper-trading REST API via `alpaca-py`.

    Setup:
        pip install alpaca-py
        Create a free paper-trading key at https://alpaca.markets
        Copy .env.example to .env and fill in ALPACA_API_KEY / ALPACA_SECRET_KEY

    Not exercised anywhere in the backtester -- this is a starting
    point for taking the bot live once you trust the backtested
    results.
    """

    def __init__(self, paper: bool = True):
        try:
            from alpaca.trading.client import TradingClient
        except ImportError as exc:
            raise ImportError("alpaca-py is not installed. Run: pip install alpaca-py") from exc

        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        if not api_key or not secret_key:
            raise EnvironmentError(
                "Set ALPACA_API_KEY and ALPACA_SECRET_KEY (see .env.example) before using AlpacaBroker."
            )
        self.client = TradingClient(api_key, secret_key, paper=paper)

    def submit_market_order(self, symbol: str, qty: float, side: str):
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        order_side = OrderSide.BUY if side.lower() == "buy" else OrderSide.SELL
        request = MarketOrderRequest(symbol=symbol, qty=qty, side=order_side, time_in_force=TimeInForce.DAY)
        return self.client.submit_order(request)

    def get_account(self):
        return self.client.get_account()

    def get_position(self, symbol: str):
        try:
            return self.client.get_open_position(symbol)
        except Exception:
            return None
