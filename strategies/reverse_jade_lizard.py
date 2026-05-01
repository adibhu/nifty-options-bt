"""
Reverse Jade Lizard (Reverse Jet Lizard):
  - Sell OTM call + Short put spread (sell OTM put, buy further OTM put)
  - Structured so total credit > put spread width → zero downside risk
  - Upside risk if spot rallies above short call (unlimited-ish)
  - Close at target profit %, stop loss, or expiry
"""

from datetime import date
from typing import Optional

import pandas as pd

from backtest import Leg, Trade
from strategies.base import PremiumExitStrategy


class ReverseJadeLizard(PremiumExitStrategy):
    name = "ReverseJadeLizard"

    def __init__(
        self,
        entry_dte: int = 14,
        call_otm_offset: int = 1,
        put_otm_offset: int = 1,
        put_spread_width: int = 100,
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.call_otm_offset = call_otm_offset
        self.put_otm_offset = put_otm_offset
        self.put_spread_width = put_spread_width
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
        calls = exp[exp["option_type"] == "CE"].sort_values("strike")
        puts = exp[exp["option_type"] == "PE"].sort_values("strike")

        otm_calls = calls[calls["strike"] > spot]
        otm_puts = puts[puts["strike"] < spot].sort_values("strike", ascending=False)

        if len(otm_calls) < self.call_otm_offset or len(otm_puts) <= self.put_otm_offset:
            return None

        short_call_k = float(otm_calls.iloc[self.call_otm_offset - 1]["strike"])
        short_put_k = float(otm_puts.iloc[self.put_otm_offset - 1]["strike"])
        long_put_k = short_put_k - self.put_spread_width

        def get_price(strike: float, opt: str) -> Optional[float]:
            row = exp[(exp["strike"] == strike) & (exp["option_type"] == opt)]
            if row.empty:
                return None
            px = float(row["settle_price"].iloc[0])
            return px if px > 0 else None

        sc = get_price(short_call_k, "CE")
        sp = get_price(short_put_k, "PE")
        lp = get_price(long_put_k, "PE")

        if any(p is None for p in [sc, sp, lp]):
            return None

        net_credit = sc + sp - lp
        if net_credit <= 0:
            return None

        return [
            Leg(expiry=expiry, strike=short_call_k, option_type="CE", side="SELL", lots=self.lots, entry_price=sc),
            Leg(expiry=expiry, strike=short_put_k,  option_type="PE", side="SELL", lots=self.lots, entry_price=sp),
            Leg(expiry=expiry, strike=long_put_k,   option_type="PE", side="BUY",  lots=self.lots, entry_price=lp),
        ]
