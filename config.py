from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "nifty_options.duckdb"

DATA_DIR.mkdir(parents=True, exist_ok=True)

START_YEAR = 2015
END_YEAR = 2026

RISK_FREE_RATE = 0.065  # ~6.5% annualised

NSE_BASE_URL = "https://nsearchives.nseindia.com/content/historical/DERIVATIVES"
REQUEST_DELAY = 1.2   # seconds between downloads — be polite to NSE
MAX_RETRIES = 3
