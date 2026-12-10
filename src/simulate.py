"""Trading simulations on the model predictions.

Two families:

1. **Vector simulations** (fast, approximate). Every 5th trading day we buy the selected
   stocks at the next open and sell 5 days later; returns compound week to week. Five
   staggered start days are averaged so the result does not depend on the weekday.
   Each strategy writes ``simN_invest`` / ``simN_net`` columns next to every prediction.

2. **Exact simulation** (day-by-day loop over a cash account). Real capital, at most K
   concurrent positions, capital gains reinvested, position size scaled by probability,
   stop-loss checked on the daily low, optional market-regime filter, optional Nifty
   futures hedge, and "extend instead of sell" when a held stock is picked again
   (saves two commissions). This is the strategy the live pipeline runs.

Benchmarks: Nifty 50 and Nifty 500 buy-and-hold (price indices, dividends ~1.3%/yr not
included, which slightly flatters the benchmark's weakness, not ours).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from src import config as C

COST = C.COST_PER_SIDE


# ============================================================ metrics
def perf(equity: pd.Series, rf: float = 0.0) -> dict:
    """CAGR, volatility, Sharpe, max drawdown of a daily equity curve."""
    equity = equity.dropna()
    r = equity.pct_change().dropna()
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1 / years) - 1 if years > 0 else np.nan
    vol = r.std() * np.sqrt(252)
    sharpe = (r.mean() * 252 - rf) / vol if vol > 0 else np.nan
    dd = equity / equity.cummax() - 1
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "max_dd": dd.min(),
            "total_return": equity.iloc[-1] / equity.iloc[0] - 1, "years": years}


def benchmark_curves(start, end) -> pd.DataFrame:
    ind = pd.read_parquet(C.PROCESSED_DIR / "indices.parquet").set_index("date").sort_index()
    ind = ind.loc[start:end, ["nifty_close", "n500_close"]].dropna()
    return ind / ind.iloc[0]


# ============================================================ vector simulations
VECTOR_RULES = {
    # custom decision rule: only very-high-probability events (threshold from VALID)
    "sim1_threshold": "p >= thr95",
    "sim2_top10": "top 10 per day",
    "sim3_top10_regime": "top 10, only when Nifty > 200d SMA and VIX < 22",
    "sim4_top10_hedged": "top 10 long, short Nifty futures of equal value",
    "sim5_top20": "top 20 per day",
}


def add_vector_fields(pr: pd.DataFrame, col: str, thr95: float) -> pd.DataFrame:
    """Per-prediction invest flags and net returns for every vector strategy."""
    pr = pr.copy()
    rk = pr.groupby("date")[col].rank(ascending=False, method="first")
    net = pr["ret_fwd"] - 2 * COST
    regime = (pr["nifty_close_sma200"] > 0) & (pr["vix"] < 22)
    flags = {
        "sim1_threshold": pr[col] >= thr95,
        "sim2_top10": rk <= 10,
        "sim3_top10_regime": (rk <= 10) & regime,
        "sim4_top10_hedged": rk <= 10,
        "sim5_top20": rk <= 20,
    }
    for name, f in flags.items():
        pr[f"{name}_invest"] = f.astype(int)
        r = net - pr["nifty_fwd"] - COST * 0.1 if name == "sim4_top10_hedged" else net  # futures cost is tiny
        pr[f"{name}_net"] = np.where(f, r, np.nan)
    return pr


def vector_backtest(pr: pd.DataFrame, name: str) -> dict:
    """Compound non-overlapping 5-day trades, averaged over the 5 possible start days."""
    dates = np.sort(pr["date"].unique())
    weekly = pr.groupby("date")[f"{name}_net"].mean()  # equal weight of the day's picks
    weekly = weekly.reindex(dates).fillna(0.0)  # no pick -> cash
    res = []
    for off in range(C.HORIZON):
        w = weekly.iloc[off::C.HORIZON]
        years = (w.index[-1] - w.index[0]).days / 365.25 + C.HORIZON / 252
        eq = (1 + w).cumprod()
        cagr = eq.iloc[-1] ** (1 / years) - 1
        sharpe = w.mean() / w.std() * np.sqrt(252 / C.HORIZON) if w.std() > 0 else np.nan
        dd = (eq / eq.cummax() - 1).min()
        res.append((cagr, sharpe, dd))
    a = np.array(res)
    n_tr = int(pr[f"{name}_invest"].sum())
    return {"strategy": name, "rule": VECTOR_RULES.get(name, "equal-weight universe, weekly"), "cagr": a[:, 0].mean(),
            "cagr_min": a[:, 0].min(), "cagr_max": a[:, 0].max(), "sharpe": a[:, 1].mean(),
            "max_dd": a[:, 2].mean(), "trades_all_days": n_tr,
            "avg_trade_net": pr[f"{name}_net"].mean(), "hit_rate": (pr[f"{name}_net"] > 0).sum() / max(n_tr, 1)}


# ============================================================ exact simulation
@dataclass
class Params:
    k: int = 10                  # max concurrent positions
    min_prob_pct: float = 0.0    # only buy if prediction >= this percentile of VALID predictions
    stop_loss: float | None = None   # e.g. 0.08 = exit if the low hits -8% from entry
    prob_sizing: bool = False    # bigger position for higher probability
    regime: bool = False         # trade only when Nifty > 200d SMA and VIX < 22
    hedge: bool = False          # short Nifty futures for the value of the long book
    extend: bool = True          # if a held stock is picked again, keep it instead of selling
    capital: float = 1_000_000.0  # INR


def exact_sim(pr: pd.DataFrame, prices: pd.DataFrame, col: str, p: Params, thr: float = -np.inf):
    """Day-by-day portfolio simulation. Returns (equity curve, trade log)."""
    dates = np.sort(pr["date"].unique())
    px_o = prices.pivot(index="date", columns="symbol", values="adj_open").reindex(dates)
    px_c = prices.pivot(index="date", columns="symbol", values="adj_close").reindex(dates).ffill(limit=5)
    px_l = prices.pivot(index="date", columns="symbol", values="adj_low").reindex(dates)
    ind = pd.read_parquet(C.PROCESSED_DIR / "indices.parquet").set_index("date")["nifty_close"].reindex(dates).ffill()
    # candidates of each signal day, best first
    pr = pr[pr[col] >= thr].sort_values(["date", col], ascending=[True, False])
    if p.regime:
        pr = pr[(pr["nifty_close_sma200"] > 0) & (pr["vix"] < 22)]
    # daily rank percentile among all predictions of the day (used for position sizing)
    pr = pr.assign(rank_pct=pr.groupby("date")[col].rank(pct=True))
    cands = {d: g.head(3 * p.k) for d, g in pr.groupby("date")}

    cash, positions, trades, equity = p.capital, {}, [], []
    hedge_entry = None  # Nifty level when the hedge book was last re-struck
    for i, d in enumerate(dates):
        # ---------- 1) exits: stop-loss on the low, or holding period over (at close)
        for sym in list(positions):
            pos = positions[sym]
            low, close = px_l.at[d, sym] if sym in px_l else np.nan, px_c.at[d, sym] if sym in px_c else np.nan
            exit_px, reason = None, None
            if p.stop_loss and pd.notna(low) and low <= pos["entry_px"] * (1 - p.stop_loss):
                op = px_o.at[d, sym]
                stop_px = pos["entry_px"] * (1 - p.stop_loss)
                exit_px, reason = (min(op, stop_px) if pd.notna(op) else stop_px), "stop"
            elif i >= pos["exit_i"]:
                exit_px, reason = (close if pd.notna(close) else pos["last_px"]), "time"
            if pd.notna(close):
                pos["last_px"] = close
            if exit_px is not None:
                cash += pos["shares"] * exit_px * (1 - COST)
                trades.append({"symbol": sym, "entry_date": dates[pos["entry_i"]], "exit_date": d,
                               "entry_px": pos["entry_px"], "exit_px": exit_px, "reason": reason,
                               "ret": exit_px / pos["entry_px"] * (1 - COST) / (1 + COST) - 1,
                               "value": pos["shares"] * pos["entry_px"]})
                del positions[sym]

        # ---------- 2) entries at today's open, from yesterday's signals
        if i > 0 and dates[i - 1] in cands:
            sig = cands[dates[i - 1]]
            for _, row in sig.iterrows():
                sym = row["symbol"]
                if sym in positions:
                    if p.extend:  # still a top pick: hold for another horizon, no costs
                        positions[sym]["exit_i"] = min(i - 1 + C.HORIZON, len(dates) - 1)
                    continue
                if len(positions) >= p.k:
                    continue  # keep looping: later rows may still extend held stocks
                op = px_o.at[d, sym] if sym in px_o else np.nan
                if pd.isna(op) or op <= 0:
                    continue
                port_val = cash + sum(q["shares"] * q["last_px"] for q in positions.values())
                w = 1.0 / p.k
                if p.prob_sizing:  # 0.75x .. 1.5x of the base weight by daily rank percentile
                    w *= 0.75 + 0.75 * float(row["rank_pct"])
                alloc = min(cash, port_val * w)
                if alloc < port_val * 0.02:
                    continue
                shares = alloc / (op * (1 + COST))
                cash -= shares * op * (1 + COST)
                positions[sym] = {"shares": shares, "entry_px": op, "last_px": op, "entry_i": i,
                                  "exit_i": min(i - 1 + C.HORIZON, len(dates) - 1)}

        # ---------- 3) mark to market (+ hedge P&L)
        long_val = sum(q["shares"] * q["last_px"] for q in positions.values())
        hedge_pnl = 0.0
        if p.hedge and i > 0:
            # short Nifty for yesterday's long value: P&L = -value * Nifty daily return
            prev_long = equity[-1]["long_value"] if equity else 0.0
            hedge_pnl = -prev_long * (ind.iloc[i] / ind.iloc[i - 1] - 1)
            cash += hedge_pnl
        equity.append({"date": d, "cash": cash, "long_value": long_val, "equity": cash + long_val,
                       "n_pos": len(positions)})

    eq = pd.DataFrame(equity).set_index("date")
    return eq, pd.DataFrame(trades)


# ============================================================ plots
def plot_curves(cv: pd.DataFrame, best: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for split in ["valid", "test"]:
        cols = [c for c in cv.columns if c.startswith(split + "|")]
        fig, ax = plt.subplots(figsize=(12, 5))
        for c in cols:
            s = cv[c].dropna()
            name = c.split("|")[1]
            lw = 2.5 if name == best or "benchmark" in name else 1.0
            ax.plot(s.index, s.values, lw=lw, label=name, ls="--" if "benchmark" in name else "-")
        ax.axhline(1, color="grey", lw=0.6)
        ax.set_title(f"Exact simulations vs benchmarks ({split}); best on VALID = {best}")
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(C.REPORTS_DIR / f"equity_{split}.png", dpi=110)
        plt.close(fig)
    # rolling 252-day returns, valid + test joined
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for name in [best, "benchmark_nifty", "benchmark_n500"]:
        # chain the two periods into one curve
        v, t = cv[f"valid|{name}"].dropna(), cv[f"test|{name}"].dropna()
        s = pd.concat([v, t / t.iloc[0] * v.iloc[-1]])
        ax.plot((s / s.shift(252) - 1).dropna(), label=name)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_title("Rolling 1-year return (2023 valid + 2024-26 test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.REPORTS_DIR / "rolling_returns.png", dpi=110)
    plt.close(fig)


# ============================================================ runner
def _load(col: str):
    pr = pd.read_parquet(C.PROCESSED_DIR / "predictions.parquet")
    prices = pd.read_parquet(C.PROCESSED_DIR / "prices.parquet")
    prices = prices[prices["date"] >= pr["date"].min()]
    return pr, prices


EXACT_GRID = {
    "ex1_top10": Params(k=10),
    "ex2_top10_stop_sizing": Params(k=10, stop_loss=0.08, prob_sizing=True),
    "ex3_top5_stop_sizing": Params(k=5, stop_loss=0.08, prob_sizing=True),
    "ex4_top10_regime": Params(k=10, stop_loss=0.08, prob_sizing=True, regime=True),
    "ex5_top10_hedged": Params(k=10, stop_loss=0.08, prob_sizing=True, hedge=True),
    "ex6_top20": Params(k=20, prob_sizing=True),
}


def run(col: str | None = None) -> dict:
    met = pd.read_csv(C.REPORTS_DIR / "model_metrics.csv")
    if col is None:  # model with the best VALID excess return of its top-10% picks
        best = met[met["split"] == "valid"].sort_values("excess_top10", ascending=False).iloc[0]["model"]
        col = f"pred_{best}"
    print(f"[simulate] using {col}")
    pr_all, prices = _load(col)
    thr95 = pr_all.loc[pr_all["split"] == "valid", col].quantile(0.95)

    out = {"model": col, "vector": {}, "exact": {}}
    vec_rows, ex_rows, curves = [], [], {}
    for split in ["valid", "test"]:
        pr = add_vector_fields(pr_all[pr_all["split"] == split], col, thr95)
        pr.to_parquet(C.PROCESSED_DIR / f"sim_fields_{split}.parquet", index=False)
        for name in VECTOR_RULES:
            vec_rows.append({"split": split, **vector_backtest(pr, name)})
        for name, prm in EXACT_GRID.items():
            eq, tr = exact_sim(pr, prices, col, prm)
            m = perf(eq["equity"])
            m.update({"strategy": name, "split": split, "trades": len(tr),
                      "hit_rate": (tr["ret"] > 0).mean() if len(tr) else np.nan,
                      "avg_trade": tr["ret"].mean() if len(tr) else np.nan,
                      "exposure": (eq["long_value"] / eq["equity"]).mean(), **asdict(prm)})
            ex_rows.append(m)
            curves[(split, name)] = eq["equity"] / prm.capital
            if split == "test":
                tr.to_csv(C.REPORTS_DIR / f"trades_{name}.csv", index=False)
        bm = benchmark_curves(pr["date"].min(), pr["date"].max())
        for b in bm.columns:
            ex_rows.append({"strategy": f"benchmark_{b.replace('_close', '')}", "split": split, **perf(bm[b])})
            curves[(split, f"benchmark_{b.replace('_close', '')}")] = bm[b]
        # equal-weight universe (all candidate stocks, rebalanced weekly) as a second benchmark
        pr_ew = pr.assign(ew_invest=1, ew_net=pr["ret_fwd"] - 2 * COST)
        vec_rows.append({"split": split, **vector_backtest(pr_ew, "ew")})

    vec = pd.DataFrame(vec_rows)
    ex = pd.DataFrame(ex_rows)
    vec.to_csv(C.REPORTS_DIR / "sim_vector.csv", index=False)
    ex.to_csv(C.REPORTS_DIR / "sim_exact.csv", index=False)
    cv = pd.DataFrame({f"{s}|{n}": c for (s, n), c in curves.items()})
    cv.to_parquet(C.PROCESSED_DIR / "equity_curves.parquet")
    print("\nVECTOR\n", vec.round(4).to_string(index=False))
    cols = ["strategy", "split", "cagr", "sharpe", "max_dd", "vol", "trades", "hit_rate", "exposure"]
    print("\nEXACT\n", ex[cols].round(4).to_string(index=False))

    # best exact strategy chosen on VALID Sharpe (never on test)
    strat = ex[(ex["split"] == "valid") & ex["strategy"].str.startswith("ex")]
    best = strat.sort_values("sharpe", ascending=False).iloc[0]["strategy"]
    plot_curves(cv, best)
    cfg = {"model": col, "strategy": best, "params": asdict(EXACT_GRID[best]), "thr95": float(thr95)}
    (C.REPORTS_DIR / "best_strategy.json").write_text(json.dumps(cfg, indent=2))
    print(f"\n[simulate] best strategy on VALID: {best}")
    return cfg


if __name__ == "__main__":
    run()
