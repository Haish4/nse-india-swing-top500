"""Parse the raw NSE files into tidy tables, incrementally.

Each source is parsed into one parquet file in ``data/processed/`` (``bhav.parquet``,
``delivery.parquet``, ``indices.parquet``, ``participant.parquet``). On every run only
raw files whose date is not yet in the parquet are parsed and appended, so the daily
update takes seconds instead of re-reading 11 years of files.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

# --- one parser per source ------------------------------------------------------


def parse_bhav(path: Path) -> pd.DataFrame:
    """Equity bhavcopy (old 2016-2024 format or the UDiFF format), EQ series only."""
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw))
    df.columns = df.columns.str.strip()
    if "TckrSymb" in df.columns:  # UDiFF (from 2024-07-08)
        df = df[df["SctySrs"].str.strip() == "EQ"]
        out = pd.DataFrame({
            "symbol": df["TckrSymb"], "isin": df["ISIN"],
            "open": df["OpnPric"], "high": df["HghPric"], "low": df["LwPric"],
            "close": df["ClsPric"], "prev_close": df["PrvsClsgPric"],
            "volume": df["TtlTradgVol"], "value": df["TtlTrfVal"],
            "trades": df["TtlNbOfTxsExctd"],
        })
    else:
        df = df[df["SERIES"].str.strip() == "EQ"]
        out = pd.DataFrame({
            "symbol": df["SYMBOL"], "isin": df["ISIN"],
            "open": df["OPEN"], "high": df["HIGH"], "low": df["LOW"],
            "close": df["CLOSE"], "prev_close": df["PREVCLOSE"],
            "volume": df["TOTTRDQTY"], "value": df["TOTTRDVAL"],
            "trades": df.get("TOTALTRADES", np.nan),
        })
    out["symbol"] = out["symbol"].str.strip()
    out["date"] = pd.Timestamp(path.stem)
    return out


def parse_delivery(path: Path) -> pd.DataFrame:
    """MTO security-wise delivery file. Data rows start with record type 20."""
    rows = []
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split(",")
        if len(parts) >= 7 and parts[0].strip() == "20" and parts[3].strip() == "EQ":
            rows.append((parts[2].strip(), parts[5].strip(), parts[6].strip()))
    df = pd.DataFrame(rows, columns=["symbol", "deliv_qty", "deliv_pct"])
    df["deliv_qty"] = pd.to_numeric(df["deliv_qty"], errors="coerce")
    df["deliv_pct"] = pd.to_numeric(df["deliv_pct"], errors="coerce")
    df["date"] = pd.Timestamp(path.stem)
    return df


# index name in the file (lower case) -> column prefix
INDEX_MAP = {
    "nifty 50": "nifty", "nifty 500": "n500", "nifty midcap 100": "mid100",
    "nifty smallcap 100": "small100", "nifty bank": "bank", "india vix": "vix",
}


def parse_indices(path: Path) -> pd.DataFrame:
    """All-indices close file -> one wide row (Nifty 50 OHLC + P/E, P/B, yield, VIX, ...)."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["key"] = df["Index Name"].str.strip().str.lower().map(INDEX_MAP)
    df = df.dropna(subset=["key"]).drop_duplicates("key")
    num = lambda s: pd.to_numeric(s, errors="coerce")
    row = {"date": pd.Timestamp(path.stem)}
    for _, r in df.iterrows():
        k = r["key"]
        row[f"{k}_close"] = num(r["Closing Index Value"])
        if k == "nifty":
            row["nifty_open"] = num(r["Open Index Value"])
            row["nifty_high"] = num(r["High Index Value"])
            row["nifty_low"] = num(r["Low Index Value"])
            row["nifty_pe"] = num(r["P/E"])
            row["nifty_pb"] = num(r["P/B"])
            row["nifty_dy"] = num(r["Div Yield"])
    return pd.DataFrame([row])


def parse_participant(path: Path) -> pd.DataFrame:
    """Participant-wise derivatives open interest -> one wide row per day."""
    lines = path.read_text(errors="ignore").splitlines()
    start = next(i for i, l in enumerate(lines) if l.lower().startswith("client type"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["client_type"] = df["client_type"].str.strip().str.lower()
    row = {"date": pd.Timestamp(path.stem)}
    for _, r in df[df["client_type"].isin(["fii", "dii", "client", "pro"])].iterrows():
        p = r["client_type"]
        for col in ["future_index_long", "future_index_short", "future_stock_long",
                    "future_stock_short", "option_index_call_long", "option_index_put_long",
                    "option_index_call_short", "option_index_put_short",
                    "total_long_contracts", "total_short_contracts"]:
            row[f"{p}_{col}"] = pd.to_numeric(r.get(col), errors="coerce")
    return pd.DataFrame([row])


PARSERS = {"bhav": parse_bhav, "delivery": parse_delivery,
           "indices": parse_indices, "participant": parse_participant}


def update(source: str) -> pd.DataFrame:
    """Parse new raw files of one source and append them to its parquet table."""
    out_path = C.PROCESSED_DIR / f"{source}.parquet"
    old = pd.read_parquet(out_path) if out_path.exists() else pd.DataFrame()
    done = set(old["date"].dt.strftime("%Y%m%d")) if len(old) else set()
    files = sorted(p for p in (C.RAW_DIR / source).glob("*.*") if p.stem not in done
                   and p.suffix in (".zip", ".csv"))
    parts = []
    for p in files:
        try:
            parts.append(PARSERS[source](p))
        except Exception as e:  # a corrupt file must not stop the pipeline
            print(f"[parse] skip {source}/{p.name}: {e}")
    if parts:
        new = pd.concat([old] + parts, ignore_index=True) if len(old) else pd.concat(parts, ignore_index=True)
        new = new.sort_values("date").reset_index(drop=True)
        C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        new.to_parquet(out_path, index=False)
        old = new
    print(f"[parse] {source}: +{len(parts)} files, {len(old):,} rows")
    return old


def run() -> dict[str, pd.DataFrame]:
    return {s: update(s) for s in PARSERS}


if __name__ == "__main__":
    run()
