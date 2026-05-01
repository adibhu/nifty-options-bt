"""
Short Iron Condor:
  - Sell 1st OTM call + buy further OTM call for protection (call spread)
  - Sell 1st OTM put + buy further OTM put for protection (put spread)
  - Close at target profit % of net premium, stop loss, or expiry
"""

from datetime import date
from typing import Optional

import pandas as pd

from backtest import Leg, Strategy, Trade


class IronCondor(Strategy):
    name = "IronCondor"

    def __init__(
        self,
        entry_dte: int = 14,
        otm_offset: int = 1,
        wing_width: int = 100,
        target_pct: float = 0.50,
        stop_loss_pct: float = 2.00,
        lots: int = 1,
    ):
        self.entry_dte = entry_dte
        self.otm_offset = otm_offset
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
        calls = exp[exp["option_type"] == "CE"].sort_values("strike")
        puts = exp[exp["option_type"] == "PE"].sort_values("strike")

        otm_calls = calls[calls["strike"] > spot]
        otm_puts = puts[puts["strike"] < spot].sort_values("strike", ascending=False)

        if len(otm_calls) <= self.otm_offset or len(otm_puts) <= self.otm_offset:
            return None

        short_call_k = float(otm_calls.iloc[self.otm_offset - 1]["strike"])
        short_put_k = float(otm_puts.iloc[self.otm_offset - 1]["strike"])
        long_call_k = short_call_k + self.wing_width
        long_put_k = short_put_k - self.wing_width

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
            return None  # debit condor — skip

        return [
            Leg(expiry=expiry, strike=short_call_k, option_type="CE", side="SELL", lots=self.lots, entry_price=sc),
            Leg(expiry=expiry, strike=long_call_k,  option_type="CE", side="BUY",  lots=self.lots, entry_price=lc),
            Leg(expiry=expiry, strike=short_put_k,  option_type="PE", side="SELL", lots=self.lots, entry_price=sp),
            Leg(expiry=expiry, strike=long_put_k,   option_type="PE", side="BUY",  lots=self.lots, entry_price=lp),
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
