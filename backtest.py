"""
Backtesting engine for NIFTY options strategies.

Usage:
    engine = BacktestEngine()
    result = engine.run(MyStrategy(), date(2020, 1, 1), date(2024, 12, 31))
    result.print_summary()
    result.plot_equity_curve()
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import duckdb
import numpy as np
import pandas as pd

from config import DB_PATH
from lot_sizes import get_nifty_lot_size


@dataclass
class Leg:
    expiry: date
    strike: float
    option_type: str   # CE or PE
    side: str          # BUY or SELL
    lots: int = 1
    entry_price: float = 0.0
    exit_price: float = 0.0
    exit_reason: str = ""


@dataclass
class Trade:
    entry_date: date
    legs: list[Leg]
    exit_date: Optional[date] = None
    lot_size: int = field(default=0)
    transaction_cost: float = 0.0  # total cost for this round trip (brokerage + STT + charges)
    notes: str = ""

    def __post_init__(self):
        if self.lot_size == 0:
            self.lot_size = get_nifty_lot_size(self.entry_date)

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    @property
    def entry_premium(self) -> float:
        """Net credit received (positive) or debit paid (negative)."""
        total = 0.0
        for leg in self.legs:
            sign = 1 if leg.side == "SELL" else -1
            total += sign * leg.entry_price * leg.lots * self.lot_size
        return total

    @property
    def gross_pnl(self) -> float:
        total = 0.0
        for leg in self.legs:
            sign = 1 if leg.side == "SELL" else -1
            total += sign * (leg.entry_price - leg.exit_price) * leg.lots * self.lot_size
        return total

    @property
    def pnl(self) -> float:
        return self.gross_pnl - self.transaction_cost

    def mtm_pnl(self, chain: pd.DataFrame) -> float:
        """Unrealized P&L given the current chain snapshot."""
        total = 0.0
        for leg in self.legs:
            # Convert to string for comparison to avoid datetime.date vs Timestamp mismatch
            expiry_str = str(leg.expiry)
            chain_exp_str = chain["expiry"].astype(str)
            row = chain[
                (chain_exp_str == expiry_str)
                & (chain["strike"] == leg.strike)
                & (chain["option_type"] == leg.option_type)
            ]
            if row.empty:
                continue
            current = float(row["settle_price"].iloc[0])
            sign = 1 if leg.side == "SELL" else -1
            total += sign * (leg.entry_price - current) * leg.lots * self.lot_size
        return total


class Strategy(ABC):
    name: str = "BaseStrategy"

    @abstractmethod
    def generate_legs(
        self, dt: date, chain: pd.DataFrame, spot: float
    ) -> Optional[list[Leg]]:
        """Return legs to enter a new trade, or None to skip this date."""

    def should_exit(
        self, trade: Trade, dt: date, chain: pd.DataFrame, spot: float
    ) -> tuple[bool, str]:
        """Return (True, reason) to close the trade, (False, '') to hold."""
        return False, ""


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))

    @property
    def total_pnl(self) -> float:
        return sum(t.pnl for t in self.trades)

    @property
    def win_rate(self) -> float:
        wins = sum(1 for t in self.trades if t.pnl > 0)
        return wins / len(self.trades) if self.trades else 0.0

    @property
    def avg_pnl(self) -> float:
        return self.total_pnl / len(self.trades) if self.trades else 0.0

    @property
    def max_drawdown(self) -> float:
        vals = self.equity_curve.values
        if len(vals) == 0:
            return 0.0
        peak = np.maximum.accumulate(vals)
        return float((vals - peak).min())

    @property
    def sharpe_ratio(self) -> float:
        if len(self.trades) < 2:
            return 0.0
        pnls = pd.Series([t.pnl for t in self.trades])
        std = pnls.std()
        return float(pnls.mean() / std * math.sqrt(252)) if std > 0 else 0.0

    @property
    def calmar_ratio(self) -> float:
        dd = abs(self.max_drawdown)
        return self.total_pnl / dd if dd > 0 else 0.0

    def summary(self) -> dict:
        return {
            "total_trades":       len(self.trades),
            "win_rate":           f"{self.win_rate:.1%}",
            "total_pnl":          f"₹{self.total_pnl:,.0f}",
            "avg_pnl_per_trade":  f"₹{self.avg_pnl:,.0f}",
            "max_drawdown":       f"₹{self.max_drawdown:,.0f}",
            "sharpe_ratio":       f"{self.sharpe_ratio:.2f}",
            "calmar_ratio":       f"{self.calmar_ratio:.2f}",
        }

    def print_summary(self) -> None:
        print(f"\n=== Backtest Summary ===")
        for k, v in self.summary().items():
            print(f"  {k:<25}: {v}")

    def to_trades_df(self) -> pd.DataFrame:
        rows = []
        for t in self.trades:
            exit_reason = t.legs[0].exit_reason if t.legs else ""
            row = {
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "exit_reason": exit_reason,
                "gross_pnl": round(t.gross_pnl, 2),
                "txn_cost": round(t.transaction_cost, 2),
                "pnl": round(t.pnl, 2),
                "entry_premium": round(t.entry_premium, 2),
                "lot_size": t.lot_size,
                "num_legs": len(t.legs),
            }
            for i, leg in enumerate(t.legs):
                row[f"leg{i+1}"] = f"{leg.side} {leg.option_type} {leg.strike:.0f} exp={leg.expiry}"
            rows.append(row)
        return pd.DataFrame(rows)

    def plot_equity_curve(self) -> None:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

        self.equity_curve.plot(ax=axes[0], color="steelblue", linewidth=1.5)
        axes[0].axhline(0, color="gray", linestyle="--", linewidth=0.7)
        axes[0].set_title("Cumulative P&L (₹)")
        axes[0].set_ylabel("₹")

        # Drawdown
        vals = self.equity_curve.values
        peak = np.maximum.accumulate(vals)
        drawdown = pd.Series(vals - peak, index=self.equity_curve.index)
        drawdown.plot(ax=axes[1], color="crimson", linewidth=1)
        axes[1].fill_between(drawdown.index, drawdown.values, 0, color="crimson", alpha=0.3)
        axes[1].set_title("Drawdown (₹)")
        axes[1].set_ylabel("₹")

        # Per-trade P&L
        trade_df = self.to_trades_df().set_index("entry_date")["pnl"]
        colors = ["green" if x >= 0 else "red" for x in trade_df.values]
        axes[2].bar(range(len(trade_df)), trade_df.values, color=colors, width=0.8)
        axes[2].axhline(0, color="gray", linestyle="--", linewidth=0.7)
        axes[2].set_title(f"Per-trade P&L  (win rate: {self.win_rate:.1%})")
        axes[2].set_ylabel("₹")

        plt.tight_layout()
        plt.show()


class BacktestEngine:
    def __init__(self, db_path: str = str(DB_PATH)):
        self.conn = duckdb.connect(str(db_path), read_only=True)

    def _trading_dates(self, start: date, end: date) -> list[date]:
        rows = self.conn.execute(
            "SELECT DISTINCT date FROM options_eod WHERE date BETWEEN ? AND ? ORDER BY date",
            [start, end],
        ).fetchall()
        return [r[0] for r in rows]

    def _get_chain(self, dt: date) -> pd.DataFrame:
        df = self.conn.execute(
            """
            SELECT *,
                   DATEDIFF('day', date, expiry) AS dte
            FROM options_eod
            WHERE date = ?
            ORDER BY expiry, strike
            """,
            [dt],
        ).df()
        # Normalise to Python date objects — DuckDB can return Timestamps
        df["date"] = pd.to_datetime(df["date"]).dt.date
        df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
        return df

    def _get_spot(self, dt: date) -> Optional[float]:
        row = self.conn.execute(
            "SELECT close FROM nifty_spot WHERE date = ?", [dt]
        ).fetchone()
        return float(row[0]) if row else None

    def _lookup_price(
        self, chain: pd.DataFrame, leg, price_col: str = "settle_price"
    ) -> Optional[float]:
        expiry_str = str(leg.expiry)
        row = chain[
            (chain["expiry"].astype(str) == expiry_str)
            & (chain["strike"] == leg.strike)
            & (chain["option_type"] == leg.option_type)
        ]
        if row.empty:
            return None
        val = row[price_col].iloc[0]
        return float(val) if pd.notna(val) and val > 0 else None

    def _close_trade(
        self,
        trade: Trade,
        dt: date,
        chain: pd.DataFrame,
        spot: Optional[float],
        reason: str,
        price_col: str = "settle_price",
    ) -> None:
        trade.exit_date = dt
        for leg in trade.legs:
            price = self._lookup_price(chain, leg, price_col)
            if price is None and spot is not None:
                price = (
                    max(0.0, spot - leg.strike)
                    if leg.option_type == "CE"
                    else max(0.0, leg.strike - spot)
                )
            leg.exit_price = price or 0.0
            leg.exit_reason = reason

    def _intraday_worst_mtm(self, trade: Trade, chain: pd.DataFrame) -> float:
        """
        Worst-case intraday MTM using each leg's HIGH (short) or LOW (long) price.
        For SELL legs the worst case is the day's HIGH; for BUY legs it's the day's LOW.
        This is conservative (slightly overstates losses) but catches large intraday moves.
        """
        total = 0.0
        for leg in trade.legs:
            expiry_str = str(leg.expiry)
            row = chain[
                (chain["expiry"].astype(str) == expiry_str)
                & (chain["strike"] == leg.strike)
                & (chain["option_type"] == leg.option_type)
            ]
            if row.empty:
                continue
            col = "high" if leg.side == "SELL" else "low"
            if col not in row.columns:
                col = "settle_price"
            val = row[col].iloc[0]
            if not pd.notna(val) or val <= 0:
                val = row["settle_price"].iloc[0]
            sign = 1 if leg.side == "SELL" else -1
            total += sign * (leg.entry_price - float(val)) * leg.lots * trade.lot_size
        return total

    def run(
        self,
        strategy: Strategy,
        start: date,
        end: date,
        max_concurrent_trades: int = 1,
        entry_price_col: str = "open",
        exit_price_col: str = "settle_price",
        lot_size_override: Optional[int] = None,   # None = use historical lot sizes
        transaction_cost_per_trade: float = 0.0,   # brokerage + STT + exchange charges
        intraday_sl_check: bool = True,            # use HIGH/LOW to check stop intraday
    ) -> BacktestResult:
        result = BacktestResult()
        equity: dict[date, float] = {}
        active_trades: list[Trade] = []
        cumulative_pnl = 0.0

        trading_dates = self._trading_dates(start, end)
        print(f"Running '{strategy.name}' over {len(trading_dates)} trading days…")

        for dt in trading_dates:
            chain = self._get_chain(dt)
            spot = self._get_spot(dt)

            for trade in active_trades[:]:
                leg_expired = any(str(leg.expiry) <= str(dt) for leg in trade.legs)
                if leg_expired:
                    self._close_trade(trade, dt, chain, spot, "expiry", exit_price_col)
                    active_trades.remove(trade)
                    result.trades.append(trade)
                    cumulative_pnl += trade.pnl
                    continue

                # Intraday stop check: use HIGH/LOW prices before EOD settle check
                exited = False
                if intraday_sl_check:
                    ep = trade.entry_premium
                    if ep > 0:
                        worst_mtm = self._intraday_worst_mtm(trade, chain)
                        _, sl_reason = strategy.should_exit(trade, dt, chain, spot)
                        # Re-use strategy's stop threshold by checking against worst MTM
                        # We need to know stop_loss_pct — read it from the strategy if present
                        sl_pct = getattr(strategy, "stop_loss_pct", None)
                        if sl_pct is not None and worst_mtm <= -ep * sl_pct:
                            # Stopped intraday; exit at HIGH (worst realistic price)
                            self._close_trade(trade, dt, chain, spot, "sl_intraday", "high")
                            active_trades.remove(trade)
                            result.trades.append(trade)
                            cumulative_pnl += trade.pnl
                            exited = True

                if not exited:
                    should_exit, reason = strategy.should_exit(trade, dt, chain, spot)
                    if should_exit:
                        self._close_trade(trade, dt, chain, spot, reason, exit_price_col)
                        active_trades.remove(trade)
                        result.trades.append(trade)
                        cumulative_pnl += trade.pnl

            if len(active_trades) < max_concurrent_trades and spot:
                legs = strategy.generate_legs(dt, chain, spot)
                if legs:
                    for leg in legs:
                        px = self._lookup_price(chain, leg, entry_price_col)
                        if px is not None:
                            leg.entry_price = px
                    ls = lot_size_override if lot_size_override else get_nifty_lot_size(dt)
                    active_trades.append(Trade(
                        entry_date=dt,
                        legs=legs,
                        lot_size=ls,
                        transaction_cost=transaction_cost_per_trade,
                    ))

            equity[dt] = cumulative_pnl

        if trading_dates and active_trades:
            last_dt = trading_dates[-1]
            chain = self._get_chain(last_dt)
            spot = self._get_spot(last_dt)
            for trade in active_trades:
                self._close_trade(trade, last_dt, chain, spot, "end_of_period", exit_price_col)
                result.trades.append(trade)
                cumulative_pnl += trade.pnl
            equity[last_dt] = cumulative_pnl

        result.equity_curve = pd.Series(equity)
        return result

    def close(self) -> None:
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
