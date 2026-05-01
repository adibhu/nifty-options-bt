# NIFTY 50 Options Backtester

An interactive backtesting platform for NIFTY 50 options strategies, built on 10 years of real NSE bhavcopy data.

![Python](https://img.shields.io/badge/Python-3.11+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red) ![DuckDB](https://img.shields.io/badge/DuckDB-0.10+-yellow)

## Strategies

| Strategy | Description |
|---|---|
| Short Straddle | Sell ATM call + put. Profits from IV crush and range-bound markets. |
| Short Strangle | Sell OTM call + put. Lower premium, wider profit zone. |
| Iron Condor | OTM short strangle + protective wings. Defined risk on both sides. |
| Iron Butterfly | ATM short straddle + OTM wings. Higher premium, tighter range. |
| Jade Lizard | Short OTM put + short call spread. No upside risk when credit > spread width. |
| Reverse Jade Lizard | Short OTM call + short put spread. No downside risk. |
| Batman | 2× short ATM straddle + OTM long strangle. W-shaped payoff. |
| Double Plateau | Wide-body Iron Condor with two flat profit zones. |
| Sword Straddle | Short ATM straddle + one-sided protection. Asymmetric risk. |

## Features

- **Live payoff diagrams** — Black-Scholes pricing, updates instantly as you adjust parameters
- **10 years of NSE data** — scraped from NSE bhavcopy (2015–present), stored in DuckDB
- **Configurable parameters** — DTE, profit target %, stop-loss multiplier, lot size, entry weekday, wing widths
- **Intraday stop simulation** — uses daily HIGH/LOW to detect stops without needing minute data
- **Performance metrics** — Sharpe ratio, CAGR, max drawdown, win rate, average P&L per trade
- **Monthly P&L heatmap** — year × month grid to spot seasonal patterns
- **Trade log** — filterable by exit reason and P&L range, exportable to CSV

## Setup

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Fetch historical data** (downloads NSE bhavcopy files — takes ~30–60 min first run)
```bash
python main.py
```

**3. Run the app**
```bash
streamlit run app.py
```

## Project Structure

```
├── app.py          # Streamlit UI + payoff chart + results rendering
├── backtest.py     # BacktestEngine — core simulation logic
├── strategies/     # One file per strategy, all inherit from base.py
├── scraper.py      # Downloads NSE bhavcopy ZIPs and parses into DuckDB
├── db.py           # DuckDB connection and schema
├── greeks.py       # Black-Scholes pricing and Greeks
├── lot_sizes.py    # Historical NIFTY lot sizes (NSE changed these over the years)
├── config.py       # Paths and constants
└── main.py         # CLI entry point for data ingestion
```

## Data Source

Data is fetched directly from [NSE Archives](https://nsearchives.nseindia.com/). The scraper handles both the old bhavcopy format (pre-July 2024) and the new UDiFF format (post NSE Circular 62424).

The local DuckDB file (~500MB for 10 years) is not committed — run `python main.py` to build it.
