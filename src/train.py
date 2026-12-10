"""Train and compare models that predict whether a stock beats the Nifty 50 over 5 days.

Models: DecisionTree, RandomForest (lecture models), LogisticRegression, XGBoost and an
MLP neural network (new models). Hyper-parameters are tuned on the VALID period
(2023); TEST (2024+) is touched only for the final report.

Ranking quality matters more than accuracy for this strategy: every day we only buy the
few stocks with the highest probability. So besides ROC-AUC we report
* ``prec_top10``: hit rate of the top 10% of predictions of each day,
* ``excess_top10``: average 5-day excess return over Nifty of those picks,
* ``rank_ic``: average daily Spearman correlation between prediction and excess return.

Outputs: ``models/*.joblib``, ``data/processed/predictions.parquet``, ``reports/model_metrics.csv``.
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config as C
from src import transform as T

TARGET = "y_xs"        # beat the median stock of the day (see transform.py)
REPORT = "y_beat"      # also reported: beat the Nifty 50
SEED = 42


# ------------------------------------------------------------------ data
def make_xy(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Numeric features + one-hot dummies, aligned to a fixed column list."""
    X = pd.concat([df[T.NUMERIC].astype("float32"), T.dummies(df)], axis=1)
    X.columns = [_clean(c) for c in X.columns]
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0.0)
    return X


def _clean(name: str) -> str:
    """XGBoost refuses '<', '>', '[' and ']' in feature names."""
    return name.replace("<", "lt").replace(">", "gt").replace("[", "(").replace("]", ")")


class Imputer:
    """Median imputation + clipping to the 1st/99th percentile (fitted on TRAIN)."""

    def fit(self, X: pd.DataFrame):
        self.med = X.median()
        self.lo, self.hi = X.quantile(0.01), X.quantile(0.99)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.clip(self.lo, self.hi, axis=1).fillna(self.med).fillna(0).to_numpy("float32")


# ------------------------------------------------------------------ metrics
def ranking_metrics(d: pd.DataFrame, p: np.ndarray) -> dict:
    d = d[["date", TARGET, REPORT, "excess_fwd"]].copy()
    d["p"] = p
    out = {"auc": roc_auc_score(d[TARGET], d["p"]), "auc_beat_nifty": roc_auc_score(d[REPORT], d["p"])}
    d["pct"] = d.groupby("date")["p"].rank(pct=True)
    top = d[d["pct"] > 0.9]
    out["prec_top10"] = top[TARGET].mean()
    out["beat_nifty_top10"] = top[REPORT].mean()
    out["excess_top10"] = top["excess_fwd"].mean()
    out["excess_bottom10"] = d[d["pct"] <= 0.1]["excess_fwd"].mean()
    out["base_beat_nifty"] = d[REPORT].mean()
    ic = d.groupby("date")[["p", "excess_fwd"]].corr(method="spearman").xs("p", level=1)["excess_fwd"]
    out["rank_ic"] = ic.mean()
    out["rank_ic_ir"] = ic.mean() / ic.std()
    return out


# ------------------------------------------------------------------ tuning
def tune_xgb(Xtr, ytr, Xva, yva, n_iter: int = 10) -> tuple[dict, list]:
    """Random search over XGBoost parameters with early stopping on VALID AUC."""
    rng = np.random.default_rng(SEED)
    grid = {"max_depth": [3, 4, 5, 6], "learning_rate": [0.05, 0.1],
            "min_child_weight": [50, 200, 1000], "subsample": [0.6, 0.8],
            "colsample_bytree": [0.4, 0.6, 0.8], "reg_lambda": [1, 10, 50]}
    trials, best = [], (None, -1)
    for i in range(n_iter):
        prm = {k: v[rng.integers(len(v))] for k, v in grid.items()}
        m = XGBClassifier(n_estimators=800, tree_method="hist", eval_metric="auc",
                          early_stopping_rounds=50, n_jobs=-1, random_state=SEED, **prm)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        auc = m.best_score
        prm["n_estimators"] = int(m.best_iteration + 1)
        trials.append({**prm, "valid_auc": auc})
        print(f"  xgb trial {i}: auc={auc:.4f} {prm} [{time.strftime('%H:%M:%S')}]", flush=True)
        if auc > best[1]:
            best = (prm, auc)
    return best[0], trials


def tune_simple(make, grid: list[dict], Xtr, ytr, Xva, yva, name: str):
    best = (None, -1, None)
    for prm in grid:
        m = make(**prm).fit(Xtr, ytr)
        auc = roc_auc_score(yva, m.predict_proba(Xva)[:, 1])
        print(f"  {name} {prm}: valid auc={auc:.4f}  [{time.strftime('%H:%M:%S')}]", flush=True)
        if auc > best[1]:
            best = (prm, auc, m)
    return best


# ------------------------------------------------------------------ main
def run(n_xgb_trials: int = 8, sample: int = 250_000) -> pd.DataFrame:
    t0 = time.time()
    df = T.load()
    lab = df[df["split"].isin(["train", "valid", "test"]) & df[TARGET].notna()]
    tr, va, te = (lab[lab["split"] == s] for s in ["train", "valid", "test"])
    # fixed column list: every dummy level that occurs anywhere in the labelled data
    cols = list(T.NUMERIC) + [_clean(f"{c}_{v}") for c in T.CATEGORICAL for v in sorted(lab[c].unique())]
    Xtr, Xva, Xte = (make_xy(d, cols) for d in (tr, va, te))
    ytr, yva = tr[TARGET].values, va[TARGET].values
    print(f"[train] train {len(tr):,}  valid {len(va):,}  test {len(te):,}  features {len(cols)}")

    imp = Imputer().fit(Xtr)
    Ztr, Zva, Zte = imp.transform(Xtr), imp.transform(Xva), imp.transform(Xte)
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(tr), size=min(sample, len(tr)), replace=False)  # for slow models

    models, params = {}, {}
    print("[train] DecisionTree")
    p, _, models["dt"] = tune_simple(
        lambda **k: DecisionTreeClassifier(random_state=SEED, **k),
        [{"max_depth": d, "min_samples_leaf": 2000} for d in (4, 6, 8, 10)],
        Ztr, ytr, Zva, yva, "dt")
    params["dt"] = p
    print("[train] RandomForest")
    p, _, models["rf"] = tune_simple(
        lambda **k: RandomForestClassifier(n_estimators=120, n_jobs=-1, random_state=SEED, **k),
        [{"max_depth": d, "min_samples_leaf": 500, "max_features": f} for d in (8, 12) for f in (0.2, 0.4)],
        Ztr[sub], ytr[sub], Zva, yva, "rf")
    params["rf"] = p
    print("[train] LogisticRegression")
    p, _, models["logreg"] = tune_simple(
        lambda **k: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **k)),
        [{"C": c} for c in (0.001, 0.01, 0.1)], Ztr, ytr, Zva, yva, "logreg")
    params["logreg"] = p
    print("[train] MLP")
    p, _, models["mlp"] = tune_simple(
        lambda **k: make_pipeline(StandardScaler(), MLPClassifier(
            early_stopping=True, max_iter=30, batch_size=2048, random_state=SEED, **k)),
        [{"hidden_layer_sizes": h, "alpha": a} for h in ((64, 32), (128, 64, 32)) for a in (1e-3, 1e-2)],
        Ztr[sub], ytr[sub], Zva, yva, "mlp")
    params["mlp"] = p
    print("[train] XGBoost random search")
    p, trials = tune_xgb(Xtr, ytr, Xva, yva, n_iter=n_xgb_trials)
    params["xgb"] = p
    models["xgb"] = XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED, **p).fit(Xtr, ytr)
    pd.DataFrame(trials).to_csv(C.REPORTS_DIR / "xgb_tuning.csv", index=False)

    # ---- evaluate + store predictions
    rows, preds = [], []
    for split, d, X, Z in [("valid", va, Xva, Zva), ("test", te, Xte, Zte)]:
        out = d[T.KEYS + T.TO_PREDICT + ["split", "next_open", "min_low_fwd", "liq_rank", "vix",
                                         "nifty_close_sma200", "dist_52w_high", "deliv_pct",
                                         "vol_63d", "size_bucket", "vix_regime", "trend_regime",
                                         "deliv_bucket"]].copy()
        for name, m in models.items():
            pr = m.predict_proba(X if name == "xgb" else Z)[:, 1]
            out[f"pred_{name}"] = pr
            rows.append({"model": name, "split": split, **ranking_metrics(d, pr)})
        out["pred_ens"] = out[[f"pred_{k}" for k in ("xgb", "rf", "logreg")]].rank(pct=True).mean(axis=1)
        rows.append({"model": "ens", "split": split, **ranking_metrics(d, out["pred_ens"].values)})
        preds.append(out)
    met = pd.DataFrame(rows)
    print(met.round(4).to_string(index=False))
    C.REPORTS_DIR.mkdir(exist_ok=True)
    met.to_csv(C.REPORTS_DIR / "model_metrics.csv", index=False)
    pd.concat(preds).to_parquet(C.PROCESSED_DIR / "predictions.parquet", index=False)

    imp_xgb = pd.Series(models["xgb"].feature_importances_, index=cols).sort_values(ascending=False)
    imp_xgb.to_csv(C.REPORTS_DIR / "xgb_feature_importance.csv", header=["gain"])

    # ---- production model: same XGB params refit on all labelled history
    print("[train] refit XGBoost on train+valid+test for live predictions")
    Xall = make_xy(lab, cols)
    final = XGBClassifier(tree_method="hist", n_jobs=-1, random_state=SEED, **p).fit(Xall, lab[TARGET].values)
    C.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": final, "columns": cols, "params": p, "trained_until": str(lab["date"].max().date())},
                C.MODELS_DIR / "xgb_final.joblib")
    joblib.dump({"models": models, "imputer": imp, "columns": cols}, C.MODELS_DIR / "research_models.joblib")
    (C.REPORTS_DIR / "best_params.json").write_text(json.dumps(params, indent=2, default=str))
    print(f"[train] done in {time.time() - t0:.0f}s")
    return met


if __name__ == "__main__":
    run()
