"""Score the latest trading day and print the trades for the next session.

Uses the production XGBoost model (refit on all labelled history) and the strategy that
won on the VALID period (``reports/best_strategy.json``). Output:
``data/processed/latest_signals.csv`` plus a short text message (console / Telegram).
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from src import config as C
from src import train
from src import transform as T


def predict_latest(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = T.load() if df is None else df
    last = df["date"].max()
    today = df[df["date"] == last].copy()
    bundle = joblib.load(C.MODELS_DIR / "xgb_final.joblib")
    X = train.make_xy(today, bundle["columns"])
    today["prob"] = bundle["model"].predict_proba(X)[:, 1]
    today["rank"] = today["prob"].rank(ascending=False, method="first").astype(int)

    cfg = json.loads((C.REPORTS_DIR / "best_strategy.json").read_text())
    p = cfg["params"]
    regime_ok = bool((today["nifty_close_sma200"].iloc[0] > 0) and (today["vix"].iloc[0] < 22))
    picks = today.sort_values("prob", ascending=False).head(p["k"]).copy()
    if p.get("regime") and not regime_ok:
        picks = picks.iloc[0:0]
    w = 1.0 / p["k"] * ((0.75 + 0.75 * today["prob"].rank(pct=True).loc[picks.index]) if p.get("prob_sizing") else 1.0)
    w = np.minimum(w, 1.0 / p["k"] * 1.5)
    # a fresh book cannot exceed 100% of capital (the simulator enforces this with its cash limit)
    picks["weight"] = w / w.sum() if np.sum(w) > 1 else w
    picks["stop_price"] = picks["close"] * (1 - p["stop_loss"]) if p.get("stop_loss") else np.nan
    picks["signal_date"] = last
    picks["strategy"] = cfg["strategy"]
    picks["hedge_with_nifty_futures"] = bool(p.get("hedge"))
    out = picks[["signal_date", "symbol", "close", "prob", "rank", "weight", "stop_price",
                 "strategy", "hedge_with_nifty_futures", "deliv_pct", "ret_21d", "liq_rank"]]
    out.to_csv(C.PROCESSED_DIR / "latest_signals.csv", index=False)
    # append to a history file: used by the dashboard to monitor live performance later
    hist = C.PROCESSED_DIR / "signals_history.csv"
    out.to_csv(hist, mode="a", header=not hist.exists(), index=False)
    return out


def format_message(sig: pd.DataFrame) -> str:
    if sig.empty:
        return "NSE swing model: no trades today (regime filter is off-risk)."
    d = pd.Timestamp(sig["signal_date"].iloc[0]).date()
    lines = [f"NSE swing model - signals from {d} close (buy at next open, hold 5 trading days)",
             f"strategy: {sig['strategy'].iloc[0]}"]
    for _, r in sig.iterrows():
        stop = f" stop {r['stop_price']:.1f}" if pd.notna(r["stop_price"]) else ""
        lines.append(f"{int(r['rank']):>2}. {r['symbol']:<12} p={r['prob']:.3f} "
                     f"w={r['weight']:.1%} close {r['close']:.1f}{stop}")
    if sig["hedge_with_nifty_futures"].iloc[0]:
        lines.append("hedge: short Nifty futures for the value of the long book")
    lines.append("Research demo, not investment advice.")
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_message(predict_latest()))
