"""Monitoring dashboard (bonus): equity curves, strategy metrics, latest trades.

    streamlit run dashboard.py

It only reads files produced by the pipeline (reports/*.csv, data/processed/*), so it can
run next to the cron job on the same machine or VM. To make it live, run it on a small
cloud VM (or Streamlit Community Cloud with the data restored from Hugging Face) behind
the daily cron job: every refresh shows the newest signals and the running track record.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
R, P = ROOT / "reports", ROOT / "data" / "processed"

st.set_page_config(page_title="NSE swing model", layout="wide")
st.title("NSE India 5-day swing model")

if (P / "latest_signals.csv").exists():
    sig = pd.read_csv(P / "latest_signals.csv")
    st.subheader(f"Latest signals ({sig['signal_date'].iloc[0] if len(sig) else 'none'})")
    st.dataframe(sig, use_container_width=True)

if (P / "equity_curves.parquet").exists():
    cv = pd.read_parquet(P / "equity_curves.parquet")
    split = st.radio("period", ["test", "valid"], horizontal=True)
    cols = [c for c in cv.columns if c.startswith(split + "|")]
    pick = st.multiselect("curves", cols, default=[c for c in cols if "benchmark" in c or "ex2" in c or "ex4" in c])
    st.line_chart(cv[pick].dropna(how="all").ffill())

if (R / "sim_exact.csv").exists():
    st.subheader("Exact simulation metrics")
    st.dataframe(pd.read_csv(R / "sim_exact.csv").round(4), use_container_width=True)
if (R / "model_metrics.csv").exists():
    st.subheader("Model metrics")
    st.dataframe(pd.read_csv(R / "model_metrics.csv").round(4), use_container_width=True)
if (P / "signals_history.csv").exists():
    st.subheader("Signal history (live runs)")
    st.dataframe(pd.read_csv(P / "signals_history.csv").tail(200), use_container_width=True)
