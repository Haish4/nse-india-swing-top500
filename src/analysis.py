"""Deep dive into the predictions: where does the model work, where does it fail?

* hit rate and excess return of the top-10% picks by year, month, size, VIX regime,
  market trend and delivery bucket (TEST period)
* calibration: predicted probability vs realised beat rate
* decile spread: mean excess return by prediction decile
* per-stock: symbols the model repeatedly gets right / wrong
* "confident but wrong" trades: how they differ from confident and right ones
* monthly hit-rate stability over time
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config as C
from src import transform as T


def run(col: str | None = None) -> dict:
    R = C.REPORTS_DIR
    if col is None:
        col = json.loads((R / "best_strategy.json").read_text())["model"]
    pr = pd.read_parquet(C.PROCESSED_DIR / "predictions.parquet")
    te = pr[pr["split"] == "test"].copy()
    te["pct"] = te.groupby("date")[col].rank(pct=True)
    te["decile"] = (te["pct"] * 10).clip(upper=9.999).astype(int)
    top = te[te["pct"] > 0.9].copy()
    top["year"] = top["date"].dt.year
    top["month"] = top["date"].dt.month

    out = {}
    rows = []
    for by in ["year", "month", "size_bucket", "vix_regime", "trend_regime", "deliv_bucket"]:
        g = top.groupby(by).agg(n=("y_beat", "size"), hit=("y_beat", "mean"),
                                excess=("excess_fwd", "mean")).reset_index()
        base = te.groupby(te["date"].dt.year if by == "year" else
                          te["date"].dt.month if by == "month" else te[by])["y_beat"].mean()
        g["base_rate"] = g[by].map(base)
        g.insert(0, "by", by)
        rows.append(g.rename(columns={by: "level"}))
    seg = pd.concat(rows)
    seg.to_csv(R / "analysis_segments.csv", index=False)
    out["segments"] = seg

    # calibration + decile spread
    cal = te.groupby(pd.qcut(te[col], 10, duplicates="drop"), observed=True).agg(
        pred=(col, "mean"), actual=("y_xs", "mean"))  # the model predicts y_xs
    dec = te.groupby("decile")["excess_fwd"].mean() * 100
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(cal["pred"], cal["actual"], marker="o")
    lo, hi = cal["pred"].min(), cal["pred"].max()
    ax[0].plot([lo, hi], [lo, hi], "--", color="grey")
    ax[0].set(title="calibration (TEST)", xlabel="mean predicted", ylabel="realised share beating the median stock")
    dec.plot.bar(ax=ax[1], color=["tab:red"] * 3 + ["tab:grey"] * 4 + ["tab:green"] * 3)
    ax[1].set(title="mean 5d excess % by daily prediction decile (TEST)", xlabel="decile")
    m = top.set_index("date").resample("ME")["y_beat"].mean()
    b = te.set_index("date").resample("ME")["y_beat"].mean()
    ax[2].plot(m.index, m.values, label="top-10% hit rate")
    ax[2].plot(b.index, b.values, label="base rate", alpha=0.7)
    ax[2].legend()
    ax[2].set_title("monthly hit rate (TEST)")
    fig.tight_layout()
    fig.savefig(R / "analysis_calibration_deciles.png", dpi=110)
    plt.close(fig)
    dec.to_csv(R / "analysis_deciles.csv", header=["excess_pct"])

    # per symbol
    sym = top.groupby("symbol").agg(n=("y_beat", "size"), hit=("y_beat", "mean"),
                                    excess=("excess_fwd", "mean"))
    sym = sym[sym["n"] >= 15].sort_values("excess")
    pd.concat([sym.head(15), sym.tail(15)]).to_csv(R / "analysis_symbols.csv")

    # confident and wrong vs confident and right
    feats = ["ret_21d", "vol_63d", "deliv_pct", "dist_52w_high", "liq_rank", "vix", "nifty_close_sma200"]
    data = T.load()[T.KEYS + ["ret_21d"]]
    top = top.merge(data, on=T.KEYS, how="left")
    top["outcome"] = pd.cut(top["excess_fwd"], [-10, -0.05, 0, 10], labels=["wrong_big", "wrong", "right"])
    cmp = top.groupby("outcome", observed=True)[feats + ["min_low_fwd"]].median().T
    cmp.to_csv(R / "analysis_wrong_vs_right.csv")
    out["wrong_vs_right"] = cmp
    print(seg.round(3).to_string(index=False))
    print(cmp.round(3).to_string())
    return out


if __name__ == "__main__":
    run()
