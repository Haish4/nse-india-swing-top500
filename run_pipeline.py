"""End-to-end workflow entry point (also what the cron job calls).

Regimes
-------
--mode download   fetch the newest NSE files (incremental), parse them, rebuild the
                  dataset and print the trades for the next session.
--mode file       no network: use the parsed tables / dataset already on disk (for
                  example restored with ``python -m src.storage pull <user>/<repo>``).

Steps (choose with --steps; default = daily update)
    download -> transform -> eda -> train -> simulate -> analysis -> predict

Examples
--------
    python run_pipeline.py                          # daily: download, transform, predict
    python run_pipeline.py --mode file              # same, offline (skips download)
    python run_pipeline.py --steps all              # full research re-run
    python run_pipeline.py --mode file --steps predict
"""
from __future__ import annotations

import argparse

DAILY = ["download", "transform", "predict"]
ALL = ["download", "transform", "eda", "train", "simulate", "analysis", "predict"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["download", "file"], default="download")
    ap.add_argument("--steps", nargs="*", choices=ALL + ["all"], default=None)
    a = ap.parse_args()
    steps = ALL if a.steps == ["all"] else (a.steps or DAILY)
    if a.mode == "file":
        steps = [s for s in steps if s != "download"]

    # imported lazily so `--help` works without the heavy dependencies
    from src import analysis, download, eda, notify, predict, simulate, train, transform

    for s in steps:
        print(f"\n===== {s} =====")
        if s == "download":
            download.run()
        elif s == "transform":
            transform.run()
        elif s == "eda":
            eda.run()
        elif s == "train":
            train.run()
        elif s == "simulate":
            simulate.run()
        elif s == "analysis":
            analysis.run()
        elif s == "predict":
            msg = predict.format_message(predict.predict_latest())
            print(msg)
            notify.send(msg)


if __name__ == "__main__":
    main()
