"""
Short Strangle:
  - Sell OTM call + Sell OTM put (no wing protection)
  - Higher premium than straddle but unlimited risk on both sides
  - Close at target profit %, stop loss, or expiry
"""

from datetime import date
from typing import Optional

import pandas as pd

from backtest import Leg, Trade
from strategies.base import PremiumExitStrategy


class ShortStrangle(PremiumExitStrategy):
    name = "ShortStrangle"

    def __init__(
        self,
        entry_dte: int = 7,
        otm_offset: int = 1,
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        entry_weekday: Optional[int] = None,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.otm_offset = otm_offset
        self.target_pct = target_pct
        self.stop_loss_pct = stop_loss_pct
        self.entry_weekday = entry_weekday
        self.lots = lots

    def generate_legs(
        self, dt: date, chain: pd.DataFrame, spot: float
    ) -> Optional[list[Leg]]:
        if self.entry_weekday is not None and dt.weekday() != self.entry_weekday:
            return None

        near = chain[chain["dte"].between(1, self.entry_dte)]["expiry"].unique()
        if len(near) == 0:
            return None
        expiry = pd.Timestamp(min(near)).date()

        exp = chain[chain["expiry"] == expiry]
        calls = exp[exp["option_type"] == "CE"].sort_values("strike")
        puts = exp[exp["option_type"] == "PE"].sort_values("strike")

        otm_calls = calls[calls["strike"] > spot]
        otm_puts = puts[puts["strike"] < spot].sort_values("strike", ascending=False)

        if len(otm_calls) < self.otm_offset or len(otm_puts) < self.otm_offset:
            return None

        short_call_k = float(otm_calls.iloc[self.otm_offset - 1]["strike"])
        short_put_k = float(otm_puts.iloc[self.otm_offset - 1]["strike"])

        def get_price(strike: float, opt: str) -> Optional[float]:
            row = exp[(exp["strike"] == strike) & (exp["option_type"] == opt)]
            if row.empty:
                return None
            px = float(row["settle_price"].iloc[0])
            return px if px > 0 else None

        sc = get_price(short_call_k, "CE")
        sp = get_price(short_put_k, "PE")

        if sc is None or sp is None:
            return None

        return [
            Leg(expiry=expiry, strike=short_call_k, option_type="CE", side="SELL", lots=self.lots, entry_price=sc),
            Leg(expiry=expiry, strike=short_put_k,  option_type="PE", side="SELL", lots=self.lots, entry_price=sp),
        ]
