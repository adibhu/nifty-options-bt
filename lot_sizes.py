"""
Historical NIFTY 50 lot size revisions.

NSE revises lot sizes roughly bi-annually (typically July & October) to keep
the minimum contract value above SEBI's threshold. Add rows as NSE announces
changes; entries must stay sorted ascending by effective_date.

Verify / fill in exact effective dates from NSE circulars at:
  https://nseindia.com/regulations/circulars
"""

from datetime import date
from bisect import bisect_right

# (effective_date, lot_size) — sorted ascending
_HISTORY: list[tuple[date, int]] = [
    (date(2000,  1,  1),  200),  # early days
    (date(2004,  6, 28),  100),
    (date(2010,  1,  1),   50),  # approximate — verify
    (date(2014, 11, 28),   75),  # SEBI minimum contract value revision
    (date(2024,  7, 26),   25),  # approximate — verify exact NSE circular date
    (date(2025,  4, 25),   65),  # current as of Apr 2025 — verify
]

_dates = [e[0] for e in _HISTORY]
_sizes = [e[1] for e in _HISTORY]


def get_nifty_lot_size(dt: date) -> int:
    """Return the NIFTY 50 lot size in effect on the given date."""
    idx = bisect_right(_dates, dt) - 1
    if idx < 0:
        return _sizes[0]
    return _sizes[idx]
