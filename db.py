import duckdb
from config import DB_PATH


def get_connection(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB_PATH), read_only=read_only)


def init_schema(conn: duckdb.DuckDBPyConnection) -> None:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS options_eod (
            date         DATE       NOT NULL,
            expiry       DATE       NOT NULL,
            strike       DOUBLE     NOT NULL,
            option_type  VARCHAR(2) NOT NULL,
            open         DOUBLE,
            high         DOUBLE,
            low          DOUBLE,
            close        DOUBLE,
            settle_price DOUBLE,
            contracts    INTEGER,
            value_lakh   DOUBLE,
            oi           INTEGER,
            oi_change    INTEGER,
            PRIMARY KEY (date, expiry, strike, option_type)
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS nifty_spot (
            date   DATE PRIMARY KEY,
            open   DOUBLE,
            high   DOUBLE,
            low    DOUBLE,
            close  DOUBLE,
            volume BIGINT
        )
    """)
    # Track which dates have been processed so scraping is resumable
    conn.execute("""
        CREATE TABLE IF NOT EXISTS ingested_dates (
            date   DATE PRIMARY KEY,
            status VARCHAR DEFAULT 'ok'
        )
    """)
