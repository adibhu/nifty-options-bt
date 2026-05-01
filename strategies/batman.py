"""
Batman Strategy:
  - Sell 2x ATM straddle (2 short calls + 2 short puts at ATM)
  - Buy 1x OTM strangle (1 long call + 1 long put at OTM strikes) for protection
  - Creates a W-shaped payoff: two profit humps on either side of ATM
  - Net: ratio spread that profits in a range, limited risk from OTM wings
"""

from datetime import date
from typing import Optional

import pandas as pd

from backtest import Leg, Trade
from strategies.base import PremiumExitStrategy


class Batman(PremiumExitStrategy):
    name = "Batman"

    def __init__(
        self,
        entry_dte: int = 14,
        wing_width: int = 200,
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.wing_width = wing_width
        self.target_pct = target_pct
        self.stop_loss_pct = stop_loss_pct
        self.lots = lots

    def generate_legs(
        self, dt: date, chain: pd.DataFrame, spot: float
    ) -> Optional[list[Leg]]:
        near = chain[chain["dte"].between(1, self.entry_dte)]["expiry"].unique()
        if len(near) == 0:
            return None
        expiry = pd.Timestamp(min(near)).date()

        exp = chain[chain["expiry"] == expiry]
        strikes = exp["strike"].unique()
        if len(strikes) == 0:
            return None

        atm = float(min(strikes, key=lambda k: abs(k - spot)))
        long_call_k = atm + self.wing_width
        long_put_k = atm - self.wing_width

        def get_price(strike: float, opt: str) -> Optional[float]:
            row = exp[(exp["strike"] == strike) & (exp["option_type"] == opt)]
            if row.empty:
                return None
            px = float(row["settle_price"].iloc[0])
            return px if px > 0 else None

        sc = get_price(atm, "CE")
        sp = get_price(atm, "PE")
        lc = get_price(long_call_k, "CE")
        lp = get_price(long_put_k, "PE")

        if any(p is None for p in [sc, sp, lc, lp]):
            return None

        # 2x short straddle - 1x long strangle: net credit must be positive
        net_credit = 2 * (sc + sp) - (lc + lp)
        if net_credit <= 0:
            return None

        short_lots = 2 * self.lots
        long_lots = self.lots

        return [
            Leg(expiry=expiry, strike=atm,         option_type="CE", side="SELL", lots=short_lots, entry_price=sc),
            Leg(expiry=expiry, strike=atm,         option_type="PE", side="SELL", lots=short_lots, entry_price=sp),
            Leg(expiry=expiry, strike=long_call_k, option_type="CE", side="BUY",  lots=long_lots,  entry_price=lc),
            Leg(expiry=expiry, strike=long_put_k,  option_type="PE", side="BUY",  lots=long_lots,  entry_price=lp),
        ]
