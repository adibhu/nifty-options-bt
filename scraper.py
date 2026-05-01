"""
Downloads NSE F&O bhavcopy files and loads NIFTY options data into DuckDB.

Two URL / column formats depending on date:

  Old (up to 2024-07-05):
    https://nsearchives.nseindia.com/content/historical/DERIVATIVES/YYYY/MMM/foDDMMMYYYYbhav.csv.zip

  New (from 2024-07-08, per NSE Circular 62424 dated 2024-06-12):
    https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
"""

import io
import time
import zipfile
from datetime import date, timedelta

import pandas as pd
import requests
from tqdm import tqdm

from config import MAX_RETRIES, NSE_BASE_URL, REQUEST_DELAY, START_YEAR, END_YEAR
from db import get_connection, init_schema

# NSE switched to new bhavcopy format from this date onward
_NEW_FORMAT_FROM = date(2024, 7, 8)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Encoding": "gzip, deflate",
    "Referer": "https://nsearchives.nseindia.com/",
}

# Old format column mapping
_OLD_RENAME = {
    "TIMESTAMP": "date",
    "EXPIRY_DT": "expiry",
    "STRIKE_PR": "strike",
    "OPTION_TYP": "option_type",
    "OPEN": "open",
    "HIGH": "high",
    "LOW": "low",
    "CLOSE": "close",
    "SETTLE_PR": "settle_price",
    "CONTRACTS": "contracts",
    "VAL_INLAKH": "value_lakh",
    "OPEN_INT": "oi",
    "CHG_IN_OI": "oi_change",
}

# New format column mapping (UDiFF standard, effective 2024-07-08)
_NEW_RENAME = {
    "TradDt": "date",
    "XpryDt": "expiry",
    "StrkPric": "strike",
    "OptnTp": "option_type",
    "OpnPric": "open",
    "HghPric": "high",
    "LwPric": "low",
    "ClsPric": "close",
    "SttlmPric": "settle_price",
    "TtlTradgVol": "contracts",
    "TtlTrfVal": "value_lakh",   # rupees in source; converted to lakhs below
    "OpnIntrst": "oi",
    "ChngInOpnIntrst": "oi_change",
}

_INSERT_COLS = list(_OLD_RENAME.values())


def _trading_dates(start: date, end: date):
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def _old_url(d: date) -> str:
    mon = d.strftime("%b").upper()
    fname = f"fo{d.strftime('%d')}{mon}{d.strftime('%Y')}bhav.csv.zip"
    return f"{NSE_BASE_URL}/{d.year}/{mon}/{fname}"


def _new_url(d: date) -> str:
    fname = f"BhavCopy_NSE_FO_0_0_0_{d.strftime('%Y%m%d')}_F_0000.csv.zip"
    return f"https://nsearchives.nseindia.com/content/fo/{fname}"


def _download(d: date, session: requests.Session) -> pd.DataFrame | None:
    url = _new_url(d) if d >= _NEW_FORMAT_FROM else _old_url(d)
    for attempt in range(MAX_RETRIES):
        try:
            resp = session.get(url, timeout=30)
            if resp.status_code == 404:
                return None  # holiday or non-trading day
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                with zf.open(zf.namelist()[0]) as f:
                    df = pd.read_csv(f)
            df.columns = df.columns.str.strip()
            return df
        except Exception as exc:
            if attempt == MAX_RETRIES - 1:
                print(f"\nSkipping {d}: {exc}")
                return None
            time.sleep(2 ** attempt)
    return None


def _parse_old(raw: pd.DataFrame, d: date) -> pd.DataFrame:
    mask = (raw["INSTRUMENT"] == "OPTIDX") & (raw["SYMBOL"] == "NIFTY")
    df = raw.loc[mask, list(_OLD_RENAME.keys())].rename(columns=_OLD_RENAME).copy()
    df["date"] = d
    df["expiry"] = pd.to_datetime(df["expiry"].str.strip(), format="%d-%b-%Y").dt.date
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["option_type"] = df["option_type"].str.strip()
    for col in ("open", "high", "low", "close", "settle_price", "value_lakh"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ("contracts", "oi", "oi_change"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df.dropna(subset=["strike", "option_type"])


def _parse_new(raw: pd.DataFrame, d: date) -> pd.DataFrame:
    # IDO = index derivatives options; exclude IDF (futures)
    mask = (raw["TckrSymb"] == "NIFTY") & (raw["FinInstrmTp"] == "IDO")
    df = raw.loc[mask, list(_NEW_RENAME.keys())].rename(columns=_NEW_RENAME).copy()
    df["date"] = d
    df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["option_type"] = df["option_type"].str.strip()
    for col in ("open", "high", "low", "close", "settle_price"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    # TtlTrfVal is in rupees — convert to lakhs for consistency with old format
    df["value_lakh"] = pd.to_numeric(df["value_lakh"], errors="coerce") / 1e5
    for col in ("contracts", "oi", "oi_change"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df.dropna(subset=["strike", "option_type"])


def _parse(raw: pd.DataFrame, d: date) -> pd.DataFrame:
    if d >= _NEW_FORMAT_FROM:
        return _parse_new(raw, d)
    return _parse_old(raw, d)


def reset_from(from_date: date) -> int:
    """Delete ingested_dates entries from from_date onward so they get re-fetched."""
    conn = get_connection()
    count = conn.execute(
        "SELECT COUNT(*) FROM ingested_dates WHERE date >= ?", [from_date]
    ).fetchone()[0]
    conn.execute("DELETE FROM ingested_dates WHERE date >= ?", [from_date])
    conn.close()
    return count


def run(start_year: int = START_YEAR, end_year: int = END_YEAR) -> None:
    conn = get_connection()
    init_schema(conn)

    end = min(date(end_year, 12, 31), date.today())
    all_dates = list(_trading_dates(date(start_year, 1, 1), end))
    done = {r[0] for r in conn.execute("SELECT date FROM ingested_dates").fetchall()}
    pending = [d for d in all_dates if d not in done]

    if not pending:
        print("All dates already ingested.")
        conn.close()
        return

    total_est = len(pending) * REQUEST_DELAY / 60
    print(f"Fetching {len(pending)} trading days — estimated {total_est:.0f} min at {REQUEST_DELAY}s/request")

    session = requests.Session()
    session.headers.update(_HEADERS)
    cols_placeholder = ", ".join(_INSERT_COLS)

    for d in tqdm(pending):
        raw = _download(d, session)
        status = "holiday" if raw is None else "ok"

        if raw is not None:
            parsed = _parse(raw, d)
            if not parsed.empty:
                conn.register("_tmp", parsed)
                conn.execute(f"""
                    INSERT INTO options_eod ({cols_placeholder})
                    SELECT {cols_placeholder} FROM _tmp
                    ON CONFLICT DO NOTHING
                """)
                conn.unregister("_tmp")
            else:
                status = "no_nifty_data"

        conn.execute(
            "INSERT INTO ingested_dates (date, status) VALUES (?, ?) ON CONFLICT DO NOTHING",
            [d, status],
        )
        time.sleep(REQUEST_DELAY)

    conn.close()
    print("Scrape complete.")
