"""Central configuration for the NSE India swing-trading pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# First trading day to load. 2016 gives ~11 years of daily history.
START_DATE = "2016-01-01"

# NSE serves its public archives only to browser-like clients.
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
NSE_ARCHIVE = "https://nsearchives.nseindia.com"

# NSE switched the equity bhavcopy to the UDiFF format on 2024-07-08.
UDIFF_START = "2024-07-08"

# --- universe ---------------------------------------------------------------
UNIVERSE_SIZE = 500          # top-N stocks by 63-day median traded value, re-ranked daily
MIN_PRICE = 20.0             # skip penny stocks (INR)
MIN_HISTORY = 252            # trading days of history before a stock can enter the universe

# --- target -----------------------------------------------------------------
HORIZON = 5                  # holding period in trading days (one trading week)
STRONG_EXCESS = 0.02         # y_strong: beat Nifty 50 by more than 2% over the horizon

# --- chronological split (a HORIZON-day purge gap is applied at each border) ---
TRAIN_END = "2022-12-31"
VALID_END = "2023-12-31"     # test = 2024-01-01 .. latest labelled day

# --- trading costs (delivery trades, per side, as a fraction) ----------------
# STT 0.1% + stamp duty (buy 0.015%) + exchange/SEBI/GST ~0.005% + slippage ~0.05%
COST_PER_SIDE = 0.0018
