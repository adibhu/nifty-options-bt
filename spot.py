"""Downloads NIFTY 50 EOD spot prices from Yahoo Finance (^NSEI)."""

from datetime import date

import pandas as pd
import yfinance as yf

from config import START_YEAR, END_YEAR
from db import get_connection


def fetch_and_store(start_year: int = START_YEAR, end_year: int = END_YEAR) -> None:
    conn = get_connection()

    existing = {r[0] for r in conn.execute("SELECT date FROM nifty_spot").fetchall()}

    end_date = min(date(end_year, 12, 31), date.today())
    print("Downloading NIFTY spot data from Yahoo Finance…")
    df = yf.Ticker("^NSEI").history(
        start=f"{start_year}-01-01",
        end=end_date.strftime("%Y-%m-%d"),
        auto_adjust=True,
    )

    if df.empty:
        print("No data returned from Yahoo Finance.")
        conn.close()
        return

    df.index = pd.to_datetime(df.index).date
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
    df.index.name = "date"
    df = df.reset_index()
    df["volume"] = df["volume"].astype("Int64")
    df = df[~df["date"].isin(existing)]

    if df.empty:
        print("Spot data already up to date.")
        conn.close()
        return

    conn.register("_spot", df)
    conn.execute("""
        INSERT INTO nifty_spot (date, open, high, low, close, volume)
        SELECT date, open, high, low, close, volume FROM _spot
        ON CONFLICT DO NOTHING
    """)
    conn.unregister("_spot")
    conn.close()
    print(f"Stored {len(df)} spot records.")
