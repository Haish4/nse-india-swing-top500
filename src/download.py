"""Incremental downloader for the public NSE (National Stock Exchange of India) archives.

Four daily files are fetched from nsearchives.nseindia.com (no API key, no login):

| source       | content                                                        |
|--------------|----------------------------------------------------------------|
| bhav         | equity bhavcopy: OHLC, previous close, volume, value, trades   |
| delivery     | MTO file: delivered quantity and delivery % per security       |
| indices      | all NSE indices: OHLC, P/E, P/B, dividend yield, India VIX     |
| participant  | participant-wise open interest (FII / DII / Pro / Client)      |

Files are stored untouched under ``data/raw/<source>/<YYYYMMDD>.<ext>``. A file that is
already on disk is never downloaded again, so a daily run only fetches the newest day(s).
Weekdays that return 404 (exchange holidays) are remembered in ``data/raw/holidays.txt``
once they are older than a few days, so they are not retried every run.
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

from src import config as C

SOURCES = ["bhav", "delivery", "indices", "participant"]
HOLIDAYS_FILE = C.RAW_DIR / "holidays.txt"

_session = requests.Session()
_session.headers.update({"User-Agent": C.USER_AGENT, "Accept": "*/*"})


def _url(source: str, d: dt.date) -> str:
    """Archive URL of one source for one trading day."""
    a = C.NSE_ARCHIVE
    if source == "bhav":
        if d >= pd.Timestamp(C.UDIFF_START).date():
            return f"{a}/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"
        mon = d.strftime("%b").upper()
        return f"{a}/content/historical/EQUITIES/{d:%Y}/{mon}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip"
    if source == "delivery":
        return f"{a}/archives/equities/mto/MTO_{d:%d%m%Y}.DAT"
    if source == "indices":
        return f"{a}/content/indices/ind_close_all_{d:%d%m%Y}.csv"
    if source == "participant":
        return f"{a}/content/nsccl/fao_participant_oi_{d:%d%m%Y}.csv"
    raise ValueError(source)


def raw_path(source: str, d: dt.date) -> Path:
    ext = "zip" if source == "bhav" else "csv"
    return C.RAW_DIR / source / f"{d:%Y%m%d}.{ext}"


# NSE's CDN blocks an IP for a while after a burst of requests (HTTP 403), so all
# threads share one rate limiter and back off together when a 403 shows up.
MIN_INTERVAL = 0.35          # seconds between two requests (all threads together)
_lock = threading.Lock()
_next_slot = [0.0]
_blocked_until = [0.0]


def _wait_turn() -> None:
    with _lock:
        now = time.monotonic()
        start = max(now, _next_slot[0], _blocked_until[0])
        _next_slot[0] = start + MIN_INTERVAL
    time.sleep(max(0.0, start - now))


def _fetch(source: str, d: dt.date, retries: int = 6) -> str:
    """Download one file. Returns 'ok', 'missing' (404) or 'error'."""
    path = raw_path(source, d)
    if path.exists():
        return "ok"
    for attempt in range(retries):
        try:
            _wait_turn()
            r = _session.get(_url(source, d), timeout=30)
            if r.status_code == 404:
                return "missing"
            if r.status_code == 403:  # rate-limited: pause every thread, then retry
                with _lock:
                    _blocked_until[0] = max(_blocked_until[0], time.monotonic() + 60 * (attempt + 1))
                continue
            r.raise_for_status()
            # NSE answers some bad requests with a small HTML page and status 200
            if r.content[:15].lower().startswith(b"<!doctype html") or len(r.content) < 200:
                return "missing"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return "ok"
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
    return "error"


def _load_holidays() -> set[str]:
    if HOLIDAYS_FILE.exists():
        return set(HOLIDAYS_FILE.read_text().split())
    return set()


def trading_days_on_disk() -> list[dt.date]:
    """Days for which the equity bhavcopy exists locally (= NSE trading days)."""
    folder = C.RAW_DIR / "bhav"
    if not folder.exists():
        return []
    return sorted(dt.datetime.strptime(p.stem, "%Y%m%d").date() for p in folder.glob("*.zip"))


def run(start: str | None = None, end: str | None = None, workers: int = 3) -> None:
    start_d = pd.Timestamp(start or C.START_DATE).date()
    end_d = pd.Timestamp(end).date() if end else dt.date.today()
    holidays = _load_holidays()
    weekdays = [d.date() for d in pd.bdate_range(start_d, end_d)]
    todo = [d for d in weekdays if f"{d:%Y%m%d}" not in holidays and not raw_path("bhav", d).exists()]
    print(f"[download] {len(weekdays)} weekdays, {len(todo)} bhavcopies to fetch")

    # 1) bhavcopy decides which weekdays were trading days
    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(lambda d: _fetch("bhav", d), todo))
    recent = dt.date.today() - dt.timedelta(days=5)
    new_holidays = {f"{d:%Y%m%d}" for d, s in zip(todo, status) if s == "missing" and d < recent}
    if new_holidays:
        HOLIDAYS_FILE.parent.mkdir(parents=True, exist_ok=True)
        HOLIDAYS_FILE.write_text("\n".join(sorted(holidays | new_holidays)))
    errors = [d for d, s in zip(todo, status) if s == "error"]

    # 2) the other sources only for trading days
    days = [d for d in trading_days_on_disk() if start_d <= d <= end_d]
    for source in SOURCES[1:]:
        need = [d for d in days if not raw_path(source, d).exists()]
        with ThreadPoolExecutor(workers) as ex:
            st = list(ex.map(lambda d: _fetch(source, d), need))
        miss = sum(s != "ok" for s in st)
        print(f"[download] {source}: fetched {len(need) - miss}, unavailable {miss}")

    print(f"[download] trading days on disk: {len(days)} "
          f"({days[0] if days else '-'} .. {days[-1] if days else '-'}), errors: {len(errors)}")


if __name__ == "__main__":
    run()
