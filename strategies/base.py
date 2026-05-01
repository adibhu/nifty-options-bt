"""
PremiumExitStrategy — base class for all premium-selling strategies.
Subclasses only need to implement generate_legs(); exit logic is shared.
"""

from backtest import Strategy, Trade
from datetime import date
import pandas as pd
from typing import Optional


class PremiumExitStrategy(Strategy):
    target_pct: float = 0.50
    stop_loss_pct: float = 1.00

    def should_exit(
        self, trade: Trade, dt: date, chain: pd.DataFrame, spot: float
    ) -> tuple[bool, str]:
        ep = trade.entry_premium
        if ep <= 0:
            return False, ""
        mtm = trade.mtm_pnl(chain)
        if mtm >= ep * self.target_pct:
            return True, f"target_{self.target_pct:.0%}"
        if mtm <= -ep * self.stop_loss_pct:
            return True, f"sl_{self.stop_loss_pct:.0f}x"
        return False, ""
