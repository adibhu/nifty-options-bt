"""
NIFTY Options Backtest System — CLI

Commands:
  python main.py scrape     --start-year 2015 --end-year 2025
  python main.py spot       --start-year 2015 --end-year 2025
  python main.py stats
  python main.py backtest   --strategy short_straddle --start 2020-01-01 --end 2024-12-31 --plot
"""

import argparse
from datetime import date, datetime

from config import END_YEAR, START_YEAR


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


# ── commands ──────────────────────────────────────────────────────────────────

def cmd_scrape(args) -> None:
    from scraper import run
    run(args.start_year, args.end_year)


def cmd_reset(args) -> None:
    from scraper import reset_from
    from_date = _parse_date(args.from_date)
    deleted = reset_from(from_date)
    print(f"Cleared {deleted} entries from ingested_dates (from {from_date} onward).")
    print("Run 'scrape' again to re-fetch those dates.")


def cmd_spot(args) -> None:
    from spot import fetch_and_store
    fetch_and_store(args.start_year, args.end_year)


def cmd_stats(args) -> None:
    from db import get_connection
    conn = get_connection(read_only=True)

    opt_rows  = conn.execute("SELECT COUNT(*) FROM options_eod").fetchone()[0]
    opt_days  = conn.execute("SELECT COUNT(DISTINCT date) FROM options_eod").fetchone()[0]
    min_dt    = conn.execute("SELECT MIN(date) FROM options_eod").fetchone()[0]
    max_dt    = conn.execute("SELECT MAX(date) FROM options_eod").fetchone()[0]
    spot_rows = conn.execute("SELECT COUNT(*) FROM nifty_spot").fetchone()[0]
    holidays  = conn.execute("SELECT COUNT(*) FROM ingested_dates WHERE status='holiday'").fetchone()[0]
    ingested  = conn.execute("SELECT COUNT(*) FROM ingested_dates").fetchone()[0]

    conn.close()

    print(f"  Options rows      : {opt_rows:>10,}")
    print(f"  Trading days      : {opt_days:>10,}  ({min_dt} → {max_dt})")
    print(f"  Spot rows         : {spot_rows:>10,}")
    print(f"  Dates ingested    : {ingested:>10,}  ({holidays} holidays/skipped)")


def cmd_backtest(args) -> None:
    from backtest import BacktestEngine

    start = _parse_date(args.start)
    end   = _parse_date(args.end)

    if args.strategy == "short_straddle":
        from strategies.short_straddle import ShortStraddle
        strategy = ShortStraddle(
            entry_dte=args.dte,
            target_pct=args.target,
            stop_loss_pct=args.sl,
        )
    elif args.strategy == "iron_condor":
        from strategies.iron_condor import IronCondor
        strategy = IronCondor(
            entry_dte=args.dte,
            wing_width=args.wing,
            target_pct=args.target,
            stop_loss_pct=args.sl,
        )
    else:
        print(f"Unknown strategy: {args.strategy}")
        return

    with BacktestEngine() as engine:
        result = engine.run(strategy, start, end)

    result.print_summary()

    if args.output:
        df = result.to_trades_df()
        df.to_csv(args.output, index=False)
        print(f"\nTrades saved → {args.output}")

    if args.plot:
        result.plot_equity_curve()


# ── CLI setup ─────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="NIFTY Options EOD Backtest System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # scrape
    p = sub.add_parser("scrape", help="Download NSE F&O bhavcopy data")
    p.add_argument("--start-year", type=int, default=START_YEAR)
    p.add_argument("--end-year",   type=int, default=END_YEAR)
    p.set_defaults(func=cmd_scrape)

    # spot
    p = sub.add_parser("spot", help="Download NIFTY 50 spot prices (Yahoo Finance)")
    p.add_argument("--start-year", type=int, default=START_YEAR)
    p.add_argument("--end-year",   type=int, default=END_YEAR)
    p.set_defaults(func=cmd_spot)

    # stats
    p = sub.add_parser("stats", help="Show database statistics")
    p.set_defaults(func=cmd_stats)

    # reset
    p = sub.add_parser("reset", help="Clear ingested_dates from a given date so scraper re-fetches them")
    p.add_argument("--from-date", required=True, help="YYYY-MM-DD")
    p.set_defaults(func=cmd_reset)

    # backtest
    p = sub.add_parser("backtest", help="Run a strategy backtest")
    p.add_argument("--strategy", required=True,
                   choices=["short_straddle", "iron_condor"])
    p.add_argument("--start",   default="2020-01-01", help="YYYY-MM-DD")
    p.add_argument("--end",     default="2024-12-31", help="YYYY-MM-DD")
    p.add_argument("--dte",     type=int,   default=7,    help="Max DTE at entry")
    p.add_argument("--target",  type=float, default=0.50, help="Target profit as fraction of premium")
    p.add_argument("--sl",      type=float, default=2.00, help="Stop loss as multiple of premium")
    p.add_argument("--wing",    type=int,   default=100,  help="Wing width in points (iron condor)")
    p.add_argument("--output",  help="Save trade log to CSV")
    p.add_argument("--plot",    action="store_true", help="Show equity curve")
    p.set_defaults(func=cmd_backtest)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
