"""Exploratory data analysis of the modelling table (figures and tables go to ``reports/``).

* distribution of the targets (5-day return, excess return over Nifty, class balance by year)
* Spearman correlation of every numeric feature with the 5-day excess return (TRAIN only)
* forward excess return by decile of the most informative features
* excess return by the categorical buckets (delivery %, VIX regime, size, FII regime, ...)
* correlation heat-map of the top features (redundancy check)
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config as C
from src import transform as T


def run(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = T.load() if df is None else df
    R = C.REPORTS_DIR
    R.mkdir(exist_ok=True)
    lab = df[df["excess_fwd"].notna()]
    tr = lab[lab["split"] == "train"]

    # ---- 1. targets
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    lab["ret_fwd"].clip(-0.3, 0.3).hist(bins=120, ax=ax[0])
    ax[0].set_title("5-day forward return (clipped ±30%)")
    lab["excess_fwd"].clip(-0.3, 0.3).hist(bins=120, ax=ax[1], color="tab:orange")
    ax[1].set_title("5-day excess return vs Nifty 50")
    lab.groupby(lab["date"].dt.year)[["y_up", "y_beat", "y_strong"]].mean().plot(ax=ax[2], marker="o")
    ax[2].axhline(0.5, color="grey", lw=0.8)
    ax[2].set_title("share of positive labels by year")
    fig.tight_layout()
    fig.savefig(R / "eda_targets.png", dpi=110)
    plt.close(fig)
    desc = lab[["ret_fwd", "excess_fwd", "y_up", "y_beat", "y_strong"]].describe().T
    desc.to_csv(R / "eda_target_summary.csv")

    # ---- 2. feature vs target correlation (TRAIN, Spearman)
    samp = tr.sample(min(300_000, len(tr)), random_state=0)
    corr = samp[T.NUMERIC].corrwith(samp["excess_fwd"], method="spearman").sort_values()
    corr.to_csv(R / "eda_corr_excess.csv", header=["spearman_vs_excess_fwd"])
    top = pd.concat([corr.head(12), corr.tail(12)])
    fig, ax = plt.subplots(figsize=(8, 8))
    top.plot.barh(ax=ax, color=np.where(top > 0, "tab:green", "tab:red"))
    ax.set_title("Spearman correlation with 5-day excess return (TRAIN)")
    fig.tight_layout()
    fig.savefig(R / "eda_corr_excess.png", dpi=110)
    plt.close(fig)

    # ---- 3. decile plots of the strongest features
    feats = corr.abs().sort_values(ascending=False).head(6).index.tolist()
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for f, ax in zip(feats, axes.ravel()):
        q = samp.groupby(pd.qcut(samp[f].rank(method="first"), 10, labels=False))["excess_fwd"].mean()
        (q * 100).plot.bar(ax=ax, color="tab:blue")
        ax.set_title(f"{f}: mean excess % by decile")
        ax.set_xlabel("decile (0 = lowest)")
    fig.tight_layout()
    fig.savefig(R / "eda_deciles.png", dpi=110)
    plt.close(fig)

    # ---- 4. buckets
    rows = []
    for c in ["deliv_bucket", "vix_regime", "size_bucket", "fii_regime", "trend_regime",
              "rsi_bucket", "high52_bucket", "vol_bucket", "dow", "expiry_week"]:
        g = tr.groupby(c).agg(n=("excess_fwd", "size"), excess_mean=("excess_fwd", "mean"),
                              beat_rate=("y_beat", "mean"), ret_mean=("ret_fwd", "mean"))
        g.insert(0, "feature", c)
        rows.append(g.reset_index().rename(columns={c: "level"}))
    buckets = pd.concat(rows)
    buckets.to_csv(R / "eda_buckets.csv", index=False)

    # ---- 5. redundancy among the top features
    hm = samp[corr.abs().sort_values(ascending=False).head(20).index].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(hm, cmap="RdBu_r", center=0, ax=ax, annot=False)
    ax.set_title("Spearman correlation among the 20 most target-correlated features")
    fig.tight_layout()
    fig.savefig(R / "eda_feature_heatmap.png", dpi=110)
    plt.close(fig)

    # ---- 6. delivery % as a signal: is it different by trend?
    g = tr.groupby(["trend_regime", "deliv_bucket"])["excess_fwd"].mean().unstack() * 100
    g.to_csv(R / "eda_delivery_by_trend.csv")
    print("[eda] top correlations with excess_fwd:\n", top.round(4).to_string())
    print(buckets.round(4).to_string(index=False))
    return corr


if __name__ == "__main__":
    run()
