"""
Sword Straddle:
  - Short ATM straddle (sell CE + PE at ATM)
  - Buy protection only on one side (a 'sword' pointing in one direction)
  - Default: buy OTM put protection (bullish lean — tolerate upside move, cap downside loss)
  - direction='up'   → buy OTM call (bearish lean, protect against spike up)
  - direction='down' → buy OTM put  (bullish lean, protect against crash)
  - Asymmetric risk profile compared to iron butterfly
"""

from datetime import date
from typing import Literal, Optional

import pandas as pd

from backtest import Leg, Trade
from strategies.base import PremiumExitStrategy


class SwordStraddle(PremiumExitStrategy):
    name = "SwordStraddle"

    def __init__(
        self,
        entry_dte: int = 14,
        protection_width: int = 200,
        direction: Literal["up", "down"] = "down",
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.protection_width = protection_width
        self.direction = direction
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

        if self.direction == "down":
            protection_k = atm - self.protection_width
            protection_opt = "PE"
        else:
            protection_k = atm + self.protection_width
            protection_opt = "CE"

        def get_price(strike: float, opt: str) -> Optional[float]:
            row = exp[(exp["strike"] == strike) & (exp["option_type"] == opt)]
            if row.empty:
                return None
            px = float(row["settle_price"].iloc[0])
            return px if px > 0 else None

        sc = get_price(atm, "CE")
        sp = get_price(atm, "PE")
        prot = get_price(protection_k, protection_opt)

        if any(p is None for p in [sc, sp, prot]):
            return None

        net_credit = sc + sp - prot
        if net_credit <= 0:
            return None

        protection_leg = Leg(
            expiry=expiry,
            strike=protection_k,
            option_type=protection_opt,
            side="BUY",
            lots=self.lots,
            entry_price=prot,
        )

        return [
            Leg(expiry=expiry, strike=atm, option_type="CE", side="SELL", lots=self.lots, entry_price=sc),
            Leg(expiry=expiry, strike=atm, option_type="PE", side="SELL", lots=self.lots, entry_price=sp),
            protection_leg,
        ]
