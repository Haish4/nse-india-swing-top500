"""Place the day's orders through the Zerodha Kite Connect REST API (bonus: broker API).

Safety first: the default is a **dry run** that only prints the order tickets. Real orders
need all of
  * ``KITE_API_KEY`` and ``KITE_ACCESS_TOKEN`` environment variables (daily login token),
  * ``--live`` on the command line.

    python -m src.broker --capital 500000            # dry run: print the orders
    python -m src.broker --capital 500000 --live     # send CNC market orders + SL-M stops

Kite Connect is a paid Zerodha product; the code uses only documented endpoints
(``/orders/regular``, ``/portfolio/holdings``) so it can be adapted to any broker.
"""
from __future__ import annotations

import argparse
import math
import os

import pandas as pd
import requests

from src import config as C

KITE = "https://api.kite.trade"


def _headers() -> dict:
    key, tok = os.getenv("KITE_API_KEY"), os.getenv("KITE_ACCESS_TOKEN")
    if not key or not tok:
        raise RuntimeError("set KITE_API_KEY and KITE_ACCESS_TOKEN to trade live")
    return {"X-Kite-Version": "3", "Authorization": f"token {key}:{tok}"}


def order_tickets(signals: pd.DataFrame, capital: float) -> pd.DataFrame:
    """Translate weights into whole-share BUY tickets (and protective stop tickets)."""
    t = signals.copy()
    t["qty"] = [math.floor(capital * w / px) for w, px in zip(t["weight"], t["close"])]
    t = t[t["qty"] > 0]
    return t[["symbol", "qty", "close", "weight", "stop_price"]]


def place(ticket: pd.Series, live: bool) -> str:
    buy = {"tradingsymbol": ticket["symbol"], "exchange": "NSE", "transaction_type": "BUY",
           "order_type": "MARKET", "quantity": int(ticket["qty"]), "product": "CNC", "validity": "DAY"}
    if not live:
        return f"DRY RUN  BUY {buy['quantity']:>6} {buy['tradingsymbol']}"
    r = requests.post(f"{KITE}/orders/regular", data=buy, headers=_headers(), timeout=30)
    r.raise_for_status()
    msg = f"SENT BUY {buy['quantity']} {buy['tradingsymbol']}: {r.json()['data']['order_id']}"
    if pd.notna(ticket.get("stop_price")):
        stop = {**buy, "transaction_type": "SELL", "order_type": "SL-M",
                "trigger_price": round(float(ticket["stop_price"]), 1)}
        requests.post(f"{KITE}/orders/regular", data=stop, headers=_headers(), timeout=30).raise_for_status()
        msg += f" (+ SL-M at {stop['trigger_price']})"
    return msg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capital", type=float, default=500_000)
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args()
    sig = pd.read_csv(C.PROCESSED_DIR / "latest_signals.csv")
    for _, t in order_tickets(sig, a.capital).iterrows():
        print(place(t, a.live))


if __name__ == "__main__":
    main()
