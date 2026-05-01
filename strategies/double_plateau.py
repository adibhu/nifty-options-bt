"""
Double Plateau (Wide Iron Condor):
  - Iron condor with a larger gap between the two short strikes
  - Creates two flat profit zones instead of one — wider body than a standard condor
  - Short call + short put are placed further apart (body_offset strikes from ATM)
  - Wings provide protection beyond the outer strikes
"""

from datetime import date
from typing import Optional

import pandas as pd

from backtest import Leg, Trade
from strategies.base import PremiumExitStrategy


class DoublePlateau(PremiumExitStrategy):
    name = "DoublePlateau"

    def __init__(
        self,
        entry_dte: int = 14,
        body_width: int = 200,    # distance from ATM to each short strike (creates wide body)
        wing_width: int = 150,    # distance from short strike to long strike
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.body_width = body_width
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

        short_call_k = spot + self.body_width
        short_put_k = spot - self.body_width
        long_call_k = short_call_k + self.wing_width
        long_put_k = short_put_k - self.wing_width

        # snap to nearest available strikes
        strikes = sorted(exp["strike"].unique())
        if not strikes:
            return None

        def snap(target: float) -> float:
            return float(min(strikes, key=lambda k: abs(k - target)))

        short_call_k = snap(short_call_k)
        short_put_k = snap(short_put_k)
        long_call_k = snap(long_call_k)
        long_put_k = snap(long_put_k)

        # Validate structure integrity
        if not (long_put_k < short_put_k < short_call_k < long_call_k):
            return None

        def get_price(strike: float, opt: str) -> Optional[float]:
            row = exp[(exp["strike"] == strike) & (exp["option_type"] == opt)]
            if row.empty:
                return None
            px = float(row["settle_price"].iloc[0])
            return px if px > 0 else None

        sc = get_price(short_call_k, "CE")
        lc = get_price(long_call_k, "CE")
        sp = get_price(short_put_k, "PE")
        lp = get_price(long_put_k, "PE")

        if any(p is None for p in [sc, lc, sp, lp]):
            return None

        net_credit = (sc - lc) + (sp - lp)
        if net_credit <= 0:
            return None

        return [
            Leg(expiry=expiry, strike=short_call_k, option_type="CE", side="SELL", lots=self.lots, entry_price=sc),
            Leg(expiry=expiry, strike=long_call_k,  option_type="CE", side="BUY",  lots=self.lots, entry_price=lc),
            Leg(expiry=expiry, strike=short_put_k,  option_type="PE", side="SELL", lots=self.lots, entry_price=sp),
            Leg(expiry=expiry, strike=long_put_k,   option_type="PE", side="BUY",  lots=self.lots, entry_price=lp),
        ]
