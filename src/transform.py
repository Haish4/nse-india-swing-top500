"""Build the single modelling table: one row per (date, stock) for the daily top-500 universe.

Steps
-----
1. Split/bonus adjustment. NSE already adjusts ``prev_close`` on an ex-date, so
   ``close / prev_close - 1`` is the clean daily return. Cumulating it gives an adjusted
   price series without a separate corporate-actions feed.
2. Point-in-time universe: each day, the 500 most liquid EQ stocks by 63-day median traded
   value (price >= 20 INR, >= 1 year of history). Stocks that later delist stay in the
   history, so the backtest is not survivor-biased.
3. Stock features (momentum, volatility, technicals, liquidity, **delivery %**), market
   features (Nifty, India VIX, valuation, breadth), **FII/DII positioning** from the
   participant OI file, cross-sectional ranks and dummies.
4. Targets over the next HORIZON (=5) trading days, entering at the next day's open.

Output: ``data/processed/dataset.parquet`` and the feature lists defined below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src import parse

# ---------------------------------------------------------------- feature sets
STOCK_NUMERIC = [
    # momentum
    "ret_1d", "ret_5d", "ret_10d", "ret_21d", "ret_63d", "ret_126d", "ret_252d", "mom_12_1",
    "gap", "close_loc",
    # volatility / range
    "vol_21d", "vol_63d", "vol_ratio", "atr_14", "hl_range", "beta_63d", "idio_vol_63d",
    # technical
    "rsi_14", "macd_hist", "bb_pos", "close_sma20", "close_sma50", "close_sma200",
    "dist_52w_high", "dist_52w_low", "days_since_52w_high",
    # liquidity / order flow
    "log_value_med63", "value_z_63", "value_ratio_5_63", "avg_trade_size_z", "amihud_21d",
    # delivery (NSE specific)
    "deliv_pct", "deliv_pct_5d", "deliv_pct_z_63", "deliv_value_ratio",
    # relative to market
    "rel_ret_5d", "rel_ret_21d", "rel_ret_63d",
]
MARKET_NUMERIC = [
    "nifty_ret_1d", "nifty_ret_5d", "nifty_ret_21d", "nifty_close_sma200", "nifty_vol_21d",
    "vix", "vix_chg_5d", "vix_z_252", "nifty_pe", "nifty_pb", "nifty_dy", "pe_z_252",
    "mid_vs_nifty_21d", "small_vs_nifty_21d", "bank_vs_nifty_21d",
    "breadth_sma50", "breadth_adv", "breadth_52w_high", "xs_dispersion_21d",
    "fii_idx_fut_long_ratio", "fii_idx_fut_long_ratio_chg5", "fii_idx_put_call_ratio",
    "fii_stock_fut_long_ratio", "dii_stock_fut_long_ratio", "client_idx_fut_long_ratio",
    "pro_idx_fut_long_ratio",
]
RANK_NUMERIC = ["rank_ret_5d", "rank_ret_21d", "rank_ret_63d", "rank_deliv_pct_z",
                "rank_vol_21d", "rank_value_z", "rank_dist_52w_high", "liq_rank"]
NUMERIC = STOCK_NUMERIC + MARKET_NUMERIC + RANK_NUMERIC

CATEGORICAL = ["dow", "month", "expiry_week", "size_bucket", "vol_bucket", "vix_regime",
               "fii_regime", "trend_regime", "deliv_bucket", "rsi_bucket", "high52_bucket"]
TO_PREDICT = ["ret_fwd", "nifty_fwd", "excess_fwd", "excess_xs", "y_up", "y_beat", "y_strong", "y_xs"]
KEYS = ["date", "symbol"]

# --------------------------------------------------------------- helpers


def _rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def _zscore(s: pd.Series, n: int) -> pd.Series:
    m = s.rolling(n, min_periods=n // 2).mean()
    sd = s.rolling(n, min_periods=n // 2).std()
    return (s - m) / sd.replace(0, np.nan)


def market_frame(ind: pd.DataFrame, part: pd.DataFrame) -> pd.DataFrame:
    """Daily market-level features from the indices and participant OI tables."""
    m = ind.sort_values("date").drop_duplicates("date").set_index("date")
    f = pd.DataFrame(index=m.index)
    nc = m["nifty_close"]
    f["nifty_close"] = nc
    f["nifty_open"] = m["nifty_open"]
    f["nifty_ret_1d"] = nc.pct_change()
    f["nifty_ret_5d"] = nc.pct_change(5)
    f["nifty_ret_21d"] = nc.pct_change(21)
    f["nifty_close_sma200"] = nc / nc.rolling(200, min_periods=150).mean() - 1
    f["nifty_vol_21d"] = f["nifty_ret_1d"].rolling(21).std() * np.sqrt(252)
    f["vix"] = m["vix_close"]
    f["vix_chg_5d"] = m["vix_close"].pct_change(5)
    f["vix_z_252"] = _zscore(m["vix_close"], 252)
    for c in ["nifty_pe", "nifty_pb", "nifty_dy"]:
        f[c] = m[c]
    f["pe_z_252"] = _zscore(m["nifty_pe"], 252)
    for k in ["mid100", "small100", "bank"]:
        name = {"mid100": "mid", "small100": "small", "bank": "bank"}[k]
        f[f"{name}_vs_nifty_21d"] = m[f"{k}_close"].pct_change(21) - f["nifty_ret_21d"]
    f["n500_close"] = m.get("n500_close")

    p = part.sort_values("date").drop_duplicates("date").set_index("date")
    ratio = lambda a, b: p[a] / (p[a] + p[b]).replace(0, np.nan)
    f["fii_idx_fut_long_ratio"] = ratio("fii_future_index_long", "fii_future_index_short")
    f["fii_idx_fut_long_ratio_chg5"] = f["fii_idx_fut_long_ratio"].diff(5)
    f["fii_idx_put_call_ratio"] = p["fii_option_index_put_long"] / p["fii_option_index_call_long"].replace(0, np.nan)
    f["fii_stock_fut_long_ratio"] = ratio("fii_future_stock_long", "fii_future_stock_short")
    f["dii_stock_fut_long_ratio"] = ratio("dii_future_stock_long", "dii_future_stock_short")
    f["client_idx_fut_long_ratio"] = ratio("client_future_index_long", "client_future_index_short")
    f["pro_idx_fut_long_ratio"] = ratio("pro_future_index_long", "pro_future_index_short")
    # participant OI is published after the close; same-day use is fine for a next-open entry
    f[[c for c in f.columns if c.startswith(("fii_", "dii_", "client_", "pro_"))]] = \
        f[[c for c in f.columns if c.startswith(("fii_", "dii_", "client_", "pro_"))]].ffill(limit=3)

    # forward Nifty return over the same window as the stock target
    f["nifty_fwd"] = nc.shift(-C.HORIZON) / m["nifty_open"].shift(-1) - 1
    return f.reset_index()


# split / bonus price ratios (new price / old price): 1:1 bonus = 1/2, 2:1 split = 1/2,
# 1:2 bonus = 2/3, 5:1 split = 1/5, ...
CA_RATIOS = np.array([1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 10, 2 / 3, 2 / 5, 3 / 5, 3 / 4])


def corporate_action_returns(g: pd.DataFrame) -> pd.Series:
    """Daily return with split/bonus days neutralised.

    NSE usually reports an adjusted previous close on an ex-date, but not always in the older
    files (e.g. WIPRO's 1:1 bonus in 2017 shows -50%). A day is treated as a corporate action
    when BOTH the open and the close gap down by (about) the same standard ratio: real crashes
    rarely open exactly at 1/2 or 2/3 of the previous close. The return is then measured
    against the ratio-adjusted previous close.
    """
    pc = g["prev_close"].where(g["prev_close"] > 0)
    rc, ro = g["close"] / pc, g["open"] / pc
    factor = pd.Series(1.0, index=g.index)
    cand = rc < 0.8
    if cand.any():
        for ratio in CA_RATIOS:
            m = cand & ((ro / ratio - 1).abs() < 0.04) & ((rc / ratio - 1).abs() < 0.12) & (factor == 1.0)
            factor[m] = ratio
        # demergers / odd ratios: an opening gap below 60% of the previous close cannot
        # be a normal trading move (circuit limits), so measure the day from the open
        odd = cand & (factor == 1.0) & (ro < 0.6)
        factor[odd] = ro[odd]
    r = (rc / factor - 1).clip(-0.6, 1.5)
    return r.fillna(0.0)


def stock_features(g: pd.DataFrame, mkt_ret: pd.Series) -> pd.DataFrame:
    """Per-stock time-series features. ``g`` is one symbol's rows sorted by date."""
    g = g.copy()
    r = corporate_action_returns(g)
    adj_close = g["close"].iloc[0] * np.exp(np.log1p(r).cumsum())
    fac = adj_close / g["close"]
    o, h, l, c = g["open"] * fac, g["high"] * fac, g["low"] * fac, adj_close
    out = pd.DataFrame(index=g.index)
    out["adj_close"] = c
    out["adj_open"] = o
    out["adj_low"] = l
    out["ret_1d"] = r
    for n in [5, 10, 21, 63, 126, 252]:
        out[f"ret_{n}d"] = c.pct_change(n)
    out["mom_12_1"] = c.shift(21) / c.shift(252) - 1
    out["gap"] = o / (c.shift(1)) - 1
    out["close_loc"] = (c - l) / (h - l).replace(0, np.nan)
    out["vol_21d"] = r.rolling(21).std() * np.sqrt(252)
    out["vol_63d"] = r.rolling(63).std() * np.sqrt(252)
    out["vol_ratio"] = out["vol_21d"] / out["vol_63d"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    out["atr_14"] = tr.rolling(14).mean() / c
    out["hl_range"] = (h - l) / c
    mr = mkt_ret.reindex(g["date"]).values
    mr = pd.Series(mr, index=g.index)
    cov = r.rolling(63).cov(mr)
    out["beta_63d"] = cov / mr.rolling(63).var()
    out["idio_vol_63d"] = (r - out["beta_63d"] * mr).rolling(63).std() * np.sqrt(252)
    out["rsi_14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    out["macd_hist"] = (macd - macd.ewm(span=9).mean()) / c
    sma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    out["bb_pos"] = (c - sma20) / (2 * sd20)
    out["close_sma20"] = c / sma20 - 1
    out["close_sma50"] = c / c.rolling(50).mean() - 1
    out["close_sma200"] = c / c.rolling(200, min_periods=150).mean() - 1
    hi252 = c.rolling(252, min_periods=200).max()
    out["dist_52w_high"] = c / hi252 - 1
    out["dist_52w_low"] = c / c.rolling(252, min_periods=200).min() - 1
    out["days_since_52w_high"] = c.rolling(252, min_periods=200).apply(lambda x: len(x) - 1 - x.argmax(), raw=True)
    out["at_52w_high"] = (c >= hi252 * 0.999).astype(float)
    v = g["value"].astype(float)
    out["value_med63"] = v.rolling(63, min_periods=40).median()
    out["log_value_med63"] = np.log1p(out["value_med63"])
    out["value_z_63"] = _zscore(np.log1p(v), 63)
    out["value_ratio_5_63"] = v.rolling(5).mean() / v.rolling(63).mean()
    ats = np.log1p(v / g["trades"].replace(0, np.nan))
    out["avg_trade_size_z"] = _zscore(ats, 63)
    out["amihud_21d"] = (r.abs() / v.replace(0, np.nan) * 1e9).rolling(21).mean()
    dp = g["deliv_pct"]
    out["deliv_pct"] = dp
    out["deliv_pct_5d"] = dp.rolling(5, min_periods=3).mean()
    out["deliv_pct_z_63"] = _zscore(dp, 63)
    out["deliv_value_ratio"] = (g["deliv_qty"] * g["close"]).rolling(5).mean() / \
        (g["deliv_qty"] * g["close"]).rolling(63).mean()
    out["n_hist"] = np.arange(1, len(g) + 1)
    # target: buy at the next open, sell at the close HORIZON days after the signal
    out["ret_fwd"] = c.shift(-C.HORIZON) / o.shift(-1) - 1
    # path information for stop-loss simulation (worst low during the holding window)
    lows = pd.concat([l.shift(-k) for k in range(1, C.HORIZON + 1)], axis=1).min(axis=1)
    out["min_low_fwd"] = lows / o.shift(-1) - 1
    out["next_open"] = o.shift(-1)
    return out


def build(save: bool = True) -> pd.DataFrame:
    tabs = parse.run()
    bhav, deliv = tabs["bhav"], tabs["delivery"]
    mkt = market_frame(tabs["indices"], tabs["participant"])

    px = bhav.merge(deliv, on=["date", "symbol"], how="left")
    px = px[(px["close"] > 0) & (px["prev_close"] > 0)].sort_values(["symbol", "date"])
    px = px.drop_duplicates(["symbol", "date"])

    # rough pre-filter: symbols that ever had enough liquidity to be in a top-500 list
    med = px.groupby("symbol")["value"].median()
    keep = med[med > med.quantile(0.35)].index
    px = px[px["symbol"].isin(keep)]
    mret = mkt.set_index("date")["nifty_ret_1d"]

    feats = []
    for sym, g in px.groupby("symbol", sort=False):
        if len(g) < C.MIN_HISTORY:
            continue
        f = stock_features(g, mret)
        f["date"] = g["date"].values
        f["symbol"] = sym
        f["close"] = g["close"].values
        feats.append(f)
    df = pd.concat(feats, ignore_index=True)
    # adjusted prices of every stock (also outside the universe) for the exact simulator
    if save:
        df[["date", "symbol", "adj_open", "adj_close", "adj_low"]].astype(
            {"adj_open": "float32", "adj_close": "float32", "adj_low": "float32"}
        ).to_parquet(C.PROCESSED_DIR / "prices.parquet", index=False)

    # ---- point-in-time universe
    elig = (df["n_hist"] >= C.MIN_HISTORY) & (df["close"] >= C.MIN_PRICE) & df["value_med63"].notna()
    df = df[elig].copy()
    df["liq_rank"] = df.groupby("date")["value_med63"].rank(ascending=False, method="first")
    df = df[df["liq_rank"] <= C.UNIVERSE_SIZE].copy()

    # ---- market + breadth (breadth is computed on the universe itself)
    df = df.merge(mkt, on="date", how="left")
    df["rel_ret_5d"] = df["ret_5d"] - df["nifty_ret_5d"]
    df["rel_ret_21d"] = df["ret_21d"] - df["nifty_ret_21d"]
    df["rel_ret_63d"] = df["ret_63d"] - df.groupby("date")["ret_63d"].transform("median")
    by = df.groupby("date")
    df["breadth_sma50"] = by["close_sma50"].transform(lambda s: (s > 0).mean())
    df["breadth_adv"] = by["ret_1d"].transform(lambda s: (s > 0).mean())
    df["breadth_52w_high"] = by["at_52w_high"].transform("mean")
    df["xs_dispersion_21d"] = by["ret_21d"].transform("std")
    for src, dst in [("ret_5d", "rank_ret_5d"), ("ret_21d", "rank_ret_21d"), ("ret_63d", "rank_ret_63d"),
                     ("deliv_pct_z_63", "rank_deliv_pct_z"), ("vol_21d", "rank_vol_21d"),
                     ("value_z_63", "rank_value_z"), ("dist_52w_high", "rank_dist_52w_high")]:
        df[dst] = by[src].rank(pct=True)

    # ---- targets
    df["excess_fwd"] = df["ret_fwd"] - df["nifty_fwd"]
    df["y_up"] = (df["ret_fwd"] > 0).astype("float")
    df["y_beat"] = (df["excess_fwd"] > 0).astype("float")
    df["y_strong"] = (df["excess_fwd"] > C.STRONG_EXCESS).astype("float")
    # cross-sectional target (the model target): beat the median stock of the same day.
    # It removes the market-timing part of the label (did small/mid caps beat Nifty this
    # week?) that does not generalise, and keeps what a stock picker needs: the ranking.
    df["excess_xs"] = df["ret_fwd"] - df.groupby("date")["ret_fwd"].transform("median")
    df["y_xs"] = (df["excess_xs"] > 0).astype("float")
    for y in ["y_up", "y_beat", "y_strong", "y_xs"]:
        df.loc[df["excess_fwd"].isna(), y] = np.nan

    df = add_dummies(df)
    df["split"] = split_labels(df["date"])
    df = df.sort_values(KEYS).reset_index(drop=True)
    num = df.select_dtypes("float64").columns
    df[num] = df[num].astype("float32")
    if save:
        df.to_parquet(C.PROCESSED_DIR / "dataset.parquet", index=False)
    print(f"[transform] dataset {df.shape}, {df['symbol'].nunique()} symbols, "
          f"{df['date'].min():%Y-%m-%d}..{df['date'].max():%Y-%m-%d}")
    print(df["split"].value_counts().to_string())
    return df


def add_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """Hand-made categorical features (binned numerics, calendar, regimes)."""
    df["dow"] = df["date"].dt.dayofweek.astype(str)
    df["month"] = df["date"].dt.month.astype(str)
    # last 5 trading days of a month ~ monthly F&O expiry week
    cal = pd.Series(sorted(df["date"].unique()))
    left = cal.groupby(cal.dt.to_period("M")).transform(lambda s: np.arange(len(s))[::-1])
    df["expiry_week"] = df["date"].map(dict(zip(cal, (left < 5).astype(int).astype(str))))
    df["size_bucket"] = pd.cut(df["liq_rank"], [0, 100, 250, 500], labels=["top100", "101_250", "251_500"]).astype(str)
    train = df["date"] <= C.TRAIN_END
    q = df.loc[train, "vol_63d"].quantile([1 / 3, 2 / 3]).values  # cut points from TRAIN only
    df["vol_bucket"] = pd.cut(df["vol_63d"], [-np.inf, q[0], q[1], np.inf], labels=["low", "mid", "high"]).astype(str)
    df["vix_regime"] = pd.cut(df["vix"], [0, 13, 17, 22, np.inf], labels=["calm", "normal", "elevated", "fear"]).astype(str)
    df["fii_regime"] = pd.cut(df["fii_idx_fut_long_ratio"], [0, .3, .45, .6, 1.01],
                              labels=["very_short", "short", "neutral", "long"]).astype(str)
    df["trend_regime"] = np.where(df["nifty_close_sma200"] > 0, "bull", "bear")
    df["deliv_bucket"] = pd.cut(df["deliv_pct"], [-1, 30, 50, 70, 101], labels=["d<30", "d30_50", "d50_70", "d>70"]).astype(str)
    df["rsi_bucket"] = pd.cut(df["rsi_14"], [-1, 30, 50, 70, 101], labels=["oversold", "weak", "strong", "overbought"]).astype(str)
    df["high52_bucket"] = pd.cut(df["dist_52w_high"], [-np.inf, -.3, -.1, -.02, np.inf],
                                 labels=["far", "mid", "near", "at_high"]).astype(str)
    return df


def split_labels(d: pd.Series) -> pd.Series:
    """train / valid / test with a HORIZON-day purge gap; rows without a target are 'live'."""
    cal = np.sort(d.unique())
    idx = {x: i for i, x in enumerate(cal)}
    pos = d.map(idx)
    t_end = np.searchsorted(cal, np.datetime64(C.TRAIN_END), side="right")
    v_end = np.searchsorted(cal, np.datetime64(C.VALID_END), side="right")
    lab = np.full(len(d), "test", dtype=object)
    lab[pos < v_end] = "valid"
    lab[pos < t_end] = "train"
    lab[(pos >= t_end - C.HORIZON) & (pos < t_end)] = "purge"
    lab[(pos >= v_end - C.HORIZON) & (pos < v_end)] = "purge"
    lab[pos >= len(cal) - C.HORIZON] = "live"
    return pd.Series(lab, index=d.index)


def load() -> pd.DataFrame:
    return pd.read_parquet(C.PROCESSED_DIR / "dataset.parquet")


def dummies(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode CATEGORICAL with a fixed column set (all levels seen in the data)."""
    return pd.get_dummies(df[CATEGORICAL], prefix=CATEGORICAL, dtype="float32")


def run() -> pd.DataFrame:
    return build()


if __name__ == "__main__":
    run()
