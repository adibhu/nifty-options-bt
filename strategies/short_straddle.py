"""
Short ATM Straddle:
  - Sell ATM CE + ATM PE on entry day
  - Close at target profit % of premium received, stop loss, or expiry
"""

from datetime import date
from typing import Optional

import pandas as pd

from backtest import Leg, Strategy, Trade


class ShortStraddle(Strategy):
    name = "ShortStraddle"

    def __init__(
        self,
        entry_dte: int = 7,
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        entry_weekday: Optional[int] = None,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.target_pct = target_pct
        self.stop_loss_pct = stop_loss_pct
        self.entry_weekday = entry_weekday
        self.lots = lots

    def _atm_strike(self, chain: pd.DataFrame, expiry: date, spot: float) -> Optional[float]:
        strikes = chain[chain["expiry"] == expiry]["strike"].unique()
        if len(strikes) == 0:
            return None
        return float(min(strikes, key=lambda k: abs(k - spot)))

    def generate_legs(
        self, dt: date, chain: pd.DataFrame, spot: float
    ) -> Optional[list[Leg]]:
        if self.entry_weekday is not None and dt.weekday() != self.entry_weekday:
            return None

        near = chain[chain["dte"].between(1, self.entry_dte)]["expiry"].unique()
        if len(near) == 0:
            return None
        expiry = pd.Timestamp(min(near)).date()

        atm = self._atm_strike(chain, expiry, spot)
        if atm is None:
            return None

        def price(opt: str) -> Optional[float]:
            row = chain[
                (chain["expiry"] == expiry)
                & (chain["strike"] == atm)
                & (chain["option_type"] == opt)
            ]
            if row.empty or row["settle_price"].iloc[0] <= 0:
                return None
            return float(row["settle_price"].iloc[0])

        ce_px = price("CE")
        pe_px = price("PE")
        if ce_px is None or pe_px is None:
            return None

        return [
            Leg(expiry=expiry, strike=atm, option_type="CE", side="SELL", lots=self.lots, entry_price=ce_px),
            Leg(expiry=expiry, strike=atm, option_type="PE", side="SELL", lots=self.lots, entry_price=pe_px),
        ]

    def should_exit(
        self, trade: Trade, dt: date, chain: pd.DataFrame, spot: float
    ) -> tuple[bool, str]:
        entry_premium = trade.entry_premium
        if entry_premium <= 0:
            return False, ""

        mtm = trade.mtm_pnl(chain)
        if mtm >= entry_premium * self.target_pct:
            return True, f"target_{self.target_pct:.0%}"
        if mtm <= -entry_premium * self.stop_loss_pct:
            return True, f"stop_loss_{self.stop_loss_pct:.0f}x"
        return False, ""
