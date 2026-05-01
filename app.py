"""
NIFTY Options Backtesting Web App
Run with: streamlit run app.py
"""

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))

from backtest import BacktestEngine
from strategies import (
    Batman,
    DoublePlateau,
    IronButterfly,
    IronCondor,
    JadeLizard,
    ReverseJadeLizard,
    ShortStraddle,
    ShortStrangle,
    SwordStraddle,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="NIFTY Options Backtest",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.block-container { padding-top: 1.2rem; padding-bottom: 1rem; }

.metric-card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 10px;
    padding: 18px 14px 14px;
    text-align: center;
    height: 90px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.metric-label {
    color: #8b949e;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin-bottom: 6px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.metric-value {
    font-size: 21px;
    font-weight: 700;
    letter-spacing: -0.02em;
    line-height: 1.1;
}

.section-header {
    font-size: 15px;
    font-weight: 600;
    color: #8b949e;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin: 0.5rem 0 0.8rem;
}
</style>
""", unsafe_allow_html=True)

# ── Colour palette ────────────────────────────────────────────────────────────

_BG     = "#0e1117"
_GRID   = "#1e2530"
_GREEN  = "#3fb950"
_RED    = "#f85149"
_BLUE   = "#58a6ff"
_ORANGE = "#f0883e"
_TEXT   = "#e6edf3"
_MUTED  = "#8b949e"

STRATEGY_NAMES = [
    "Short Straddle",
    "Short Strangle",
    "Iron Condor",
    "Iron Butterfly",
    "Jade Lizard",
    "Reverse Jade Lizard",
    "Batman",
    "Double Plateau",
    "Sword Straddle",
]

STRATEGY_DESCRIPTIONS = {
    "Short Straddle":       "Sell ATM call + ATM put. High theta, high delta risk. Profits from IV crush and range-bound market.",
    "Short Strangle":       "Sell OTM call + OTM put. Lower premium than straddle but wider profit zone.",
    "Iron Condor":          "OTM short strangle + protective wings. Defined risk on both sides.",
    "Iron Butterfly":       "ATM short straddle + OTM protective wings. Higher premium, tighter profit range than condor.",
    "Jade Lizard":          "Short OTM put + short call spread. No upside risk when credit > call spread width.",
    "Reverse Jade Lizard":  "Short OTM call + short put spread. No downside risk when credit > put spread width.",
    "Batman":               "2× short ATM straddle + 1× OTM long strangle. W-shaped payoff with defined max loss.",
    "Double Plateau":       "Wide-body iron condor. Short strikes placed far from spot — two flat profit zones.",
    "Sword Straddle":       "Short ATM straddle + buy protection on one side only. Asymmetric risk profile.",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _card(label: str, value: str, color: str) -> str:
    return (
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value" style="color:{color}">{value}</div>'
        f'</div>'
    )


def _payoff_chart(
    strategy_name: str,
    wing_width: int,
    body_width: int,
    otm_offset: int,
    call_otm_offset: int,
    put_otm_offset: int,
    call_spread_width: int,
    put_spread_width: int,
    protection_width: int,
    sword_direction: str,
    dte: int,
) -> go.Figure:
    import math
    from collections import defaultdict
    from scipy.stats import norm

    S = 24_000.0
    T = max(dte, 1) / 365.0
    r, sigma, step = 0.065, 0.15, 50.0

    def bs(K: float, opt: str) -> float:
        d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        if opt == "CE":
            return max(S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2), 0.01)
        return max(K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1), 0.01)

    atm = round(S / step) * step

    # (strike, option_type, side, qty)
    raw: list[tuple] = []
    if strategy_name == "Short Straddle":
        raw = [(atm, "CE", "SELL", 1), (atm, "PE", "SELL", 1)]
    elif strategy_name == "Short Strangle":
        raw = [(atm + otm_offset * step, "CE", "SELL", 1),
               (atm - otm_offset * step, "PE", "SELL", 1)]
    elif strategy_name == "Iron Condor":
        sc_k = atm + otm_offset * step
        raw = [(sc_k, "CE", "SELL", 1), (sc_k + wing_width, "CE", "BUY", 1),
               (atm - otm_offset * step, "PE", "SELL", 1),
               (atm - otm_offset * step - wing_width, "PE", "BUY", 1)]
    elif strategy_name == "Iron Butterfly":
        raw = [(atm, "CE", "SELL", 1), (atm + wing_width, "CE", "BUY", 1),
               (atm, "PE", "SELL", 1), (atm - wing_width, "PE", "BUY", 1)]
    elif strategy_name == "Jade Lizard":
        sc_k = atm + call_otm_offset * step
        raw = [(sc_k, "CE", "SELL", 1), (sc_k + call_spread_width, "CE", "BUY", 1),
               (atm - put_otm_offset * step, "PE", "SELL", 1)]
    elif strategy_name == "Reverse Jade Lizard":
        sp_k = atm - put_otm_offset * step
        raw = [(atm + call_otm_offset * step, "CE", "SELL", 1),
               (sp_k, "PE", "SELL", 1), (sp_k - put_spread_width, "PE", "BUY", 1)]
    elif strategy_name == "Batman":
        raw = [(atm, "CE", "SELL", 2), (atm + wing_width, "CE", "BUY", 1),
               (atm, "PE", "SELL", 2), (atm - wing_width, "PE", "BUY", 1)]
    elif strategy_name == "Double Plateau":
        sc_k = atm + body_width
        raw = [(sc_k, "CE", "SELL", 1), (sc_k + wing_width, "CE", "BUY", 1),
               (atm - body_width, "PE", "SELL", 1),
               (atm - body_width - wing_width, "PE", "BUY", 1)]
    elif strategy_name == "Sword Straddle":
        if sword_direction == "down":
            raw = [(atm, "CE", "SELL", 1), (atm, "PE", "SELL", 1),
                   (atm - protection_width, "PE", "BUY", 1)]
        else:
            raw = [(atm, "CE", "SELL", 1), (atm, "PE", "SELL", 1),
                   (atm + protection_width, "CE", "BUY", 1)]

    if not raw:
        return go.Figure()

    priced = [(K, opt, side, qty, bs(K, opt)) for K, opt, side, qty in raw]

    all_ks = [K for K, *_ in raw]
    pad = max(wing_width, body_width, protection_width, call_spread_width,
              put_spread_width, 300) * 1.3
    xs = np.linspace(min(all_ks) - pad, max(all_ks) + pad, 800)

    def payoff(ST: float) -> float:
        t = 0.0
        for K, opt, side, qty, px in priced:
            intrin = max(ST - K, 0) if opt == "CE" else max(K - ST, 0)
            t += ((px - intrin) if side == "SELL" else (intrin - px)) * qty
        return t

    ys = np.array([payoff(x) for x in xs])
    max_pnl = float(ys.max())
    min_pnl = float(ys.min())

    # Breakevens via sign change
    bes = []
    for i in range(len(ys) - 1):
        if ys[i] * ys[i + 1] < 0:
            be = xs[i] + (0 - ys[i]) / (ys[i + 1] - ys[i]) * (xs[i + 1] - xs[i])
            bes.append(be)

    net_cr = sum((px if side == "SELL" else -px) * qty for _, _, side, qty, px in priced)

    fig = go.Figure()

    # Profit / loss shading
    fig.add_trace(go.Scatter(x=xs, y=np.where(ys >= 0, ys, 0),
        fill="tozeroy", fillcolor="rgba(63,185,80,0.13)",
        line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=xs, y=np.where(ys < 0, ys, 0),
        fill="tozeroy", fillcolor="rgba(248,81,73,0.13)",
        line=dict(width=0), showlegend=False, hoverinfo="skip"))

    # Payoff curve
    fig.add_trace(go.Scatter(x=xs, y=ys,
        line=dict(color=_BLUE, width=2.5), name="P&L at expiry",
        hovertemplate="Spot: %{x:,.0f}<br>P&L: %{y:+,.0f}<extra></extra>"))

    fig.add_hline(y=0, line_color=_MUTED, line_width=0.8, line_dash="dot")

    # Current spot
    fig.add_vline(x=S, line_color=_ORANGE, line_width=1.5, line_dash="dash",
                  annotation_text=f"Spot {S:,.0f}", annotation_position="top right",
                  annotation_font_color=_ORANGE, annotation_font_size=10)

    # Strike vlines — group by strike, alternate annotation position
    groups: dict = defaultdict(list)
    for K, opt, side, qty, _ in priced:
        groups[K].append((opt, side, qty))

    for i, K in enumerate(sorted(groups.keys())):
        legs_at_k = groups[K]
        has_sell = any(s == "SELL" for _, s, _ in legs_at_k)
        color = _RED if has_sell else _GREEN
        parts = []
        for opt, side, qty in legs_at_k:
            q = f"{qty}×" if qty > 1 else ""
            parts.append(f"{'▼' if side == 'SELL' else '▲'} {q}{opt}")
        label = f"<b>{K:,.0f}</b><br>" + "<br>".join(parts)
        pos = "top left" if i % 2 == 0 else "top right"
        fig.add_vline(x=K, line_color=color, line_width=1.2, line_dash="dot",
                      annotation_text=label, annotation_position=pos,
                      annotation_font_color=color, annotation_font_size=9,
                      annotation_bgcolor=_BG, annotation_bordercolor=color,
                      annotation_borderpad=3)

    # Breakeven markers
    for be in bes:
        fig.add_annotation(x=be, y=0, text=f"BE<br>{be:,.0f}",
                           showarrow=True, arrowhead=2, ax=0, ay=-38,
                           arrowcolor=_ORANGE, font=dict(color=_ORANGE, size=9),
                           bgcolor=_BG, bordercolor=_ORANGE, borderpad=2)

    # Bottom summary
    be_str = "  |  BE: " + ", ".join(f"{b:,.0f}" for b in bes) if bes else ""
    caption = (f"Max profit: {max_pnl:+,.0f}   Max loss: {min_pnl:+,.0f}"
               f"   Net credit: {net_cr:,.0f}{be_str}"
               f"   (schematic · NIFTY@24,000 · IV=15% · DTE={dte})")

    fig.update_layout(
        title=dict(text=f"<b>{strategy_name}</b> — Payoff at Expiry",
                   font=dict(color=_TEXT, size=13)),
        xaxis_title="Spot at Expiry",
        yaxis_title="P&L (per unit)",
        height=360,
        margin=dict(l=0, r=0, t=45, b=50),
        plot_bgcolor=_BG, paper_bgcolor=_BG,
        font=dict(color=_TEXT, size=11),
        showlegend=False,
    )
    fig.update_xaxes(gridcolor=_GRID, zeroline=False, tickformat=",d")
    fig.update_yaxes(gridcolor=_GRID, zeroline=False)
    fig.add_annotation(x=0.5, y=-0.18, xref="paper", yref="paper",
                       text=f"<span style='color:{_MUTED};font-size:10px'>{caption}</span>",
                       showarrow=False, align="center")
    return fig


def _build_strategy(
    strategy_name: str,
    dte: int,
    target_pct: float,
    sl_mult: float,
    lots: int,
    entry_weekday: int,
    wing_width: int,
    body_width: int,
    otm_offset: int,
    call_otm_offset: int,
    put_otm_offset: int,
    call_spread_width: int,
    put_spread_width: int,
    protection_width: int,
    sword_direction: str,
):
    kw = dict(entry_dte=dte, target_pct=target_pct, stop_loss_pct=sl_mult, lots=lots)
    if strategy_name == "Short Straddle":
        return ShortStraddle(entry_weekday=entry_weekday if entry_weekday != -1 else None, **kw)
    if strategy_name == "Short Strangle":
        return ShortStrangle(otm_offset=otm_offset, entry_weekday=entry_weekday if entry_weekday != -1 else None, **kw)
    if strategy_name == "Iron Condor":
        return IronCondor(otm_offset=otm_offset, wing_width=wing_width, **kw)
    if strategy_name == "Iron Butterfly":
        return IronButterfly(wing_width=wing_width, **kw)
    if strategy_name == "Jade Lizard":
        return JadeLizard(call_otm_offset=call_otm_offset, put_otm_offset=put_otm_offset, call_spread_width=call_spread_width, **kw)
    if strategy_name == "Reverse Jade Lizard":
        return ReverseJadeLizard(call_otm_offset=call_otm_offset, put_otm_offset=put_otm_offset, put_spread_width=put_spread_width, **kw)
    if strategy_name == "Batman":
        return Batman(wing_width=wing_width, **kw)
    if strategy_name == "Double Plateau":
        return DoublePlateau(body_width=body_width, wing_width=wing_width, **kw)
    if strategy_name == "Sword Straddle":
        return SwordStraddle(protection_width=protection_width, direction=sword_direction, **kw)
    raise ValueError(f"Unknown strategy: {strategy_name}")


@st.cache_data(show_spinner="Running backtest…")
def run_backtest(
    strategy_name: str,
    start: date,
    end: date,
    dte: int,
    target_pct: float,
    sl_mult: float,
    entry_weekday: int,
    wing_width: int,
    body_width: int,
    otm_offset: int,
    call_otm_offset: int,
    put_otm_offset: int,
    call_spread_width: int,
    put_spread_width: int,
    protection_width: int,
    sword_direction: str,
    entry_price_col: str,
    exit_price_col: str,
    lots: int,
    lot_size_override: int,
    transaction_cost: float,
    max_concurrent: int,
    intraday_sl: bool,
) -> tuple[pd.DataFrame, pd.Series]:
    strategy = _build_strategy(
        strategy_name, dte, target_pct, sl_mult, lots,
        entry_weekday, wing_width, body_width, otm_offset,
        call_otm_offset, put_otm_offset, call_spread_width, put_spread_width,
        protection_width, sword_direction,
    )
    with BacktestEngine() as engine:
        result = engine.run(
            strategy, start, end,
            max_concurrent_trades=max_concurrent,
            entry_price_col=entry_price_col,
            exit_price_col=exit_price_col,
            lot_size_override=lot_size_override if lot_size_override > 0 else None,
            transaction_cost_per_trade=transaction_cost,
            intraday_sl_check=intraday_sl,
        )
    return result.to_trades_df(), result.equity_curve


def _stats(
    trades_df: pd.DataFrame,
    equity: pd.Series,
    starting_capital: float,
    start: date,
    end: date,
) -> list[tuple]:
    pnls = trades_df["pnl"]
    n = len(pnls)
    wins = (pnls > 0).sum()
    total_pnl = pnls.sum()
    vals = equity.values
    peak = np.maximum.accumulate(vals) if len(vals) else vals
    dd = float((vals - peak).min()) if len(vals) else 0.0
    daily_ret = equity.diff().dropna()
    sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(252)) if daily_ret.std() > 0 else 0.0

    years = max((end - start).days / 365.25, 0.01)
    total_ret_pct = (total_pnl / starting_capital * 100) if starting_capital > 0 else 0.0
    final_val = starting_capital + total_pnl
    cagr = ((final_val / starting_capital) ** (1 / years) - 1) * 100 if starting_capital > 0 and final_val > 0 else 0.0
    dd_pct = (dd / starting_capital * 100) if starting_capital > 0 else 0.0

    sign = lambda v: _GREEN if v >= 0 else _RED
    return [
        ("Total Trades",    str(n),                                    _BLUE),
        ("Win Rate",        f"{wins/n:.1%}" if n else "—",             _GREEN if n and wins/n >= 0.5 else _RED),
        ("Total P&L",       f"₹{total_pnl:,.0f}",                     sign(total_pnl)),
        ("Total Return",    f"{total_ret_pct:+.1f}%",                  sign(total_ret_pct)),
        ("CAGR",            f"{cagr:+.1f}%",                           sign(cagr)),
        ("Max Drawdown",    f"₹{dd:,.0f}  ({dd_pct:.1f}%)",           _RED if dd < 0 else _MUTED),
        ("Sharpe Ratio",    f"{sharpe:.2f}",                           _GREEN if sharpe > 1 else (_ORANGE if sharpe > 0 else _RED)),
        ("Avg P&L / Trade", f"₹{pnls.mean():,.0f}" if n else "—",     sign(pnls.mean() if n else 0)),
    ]


def _equity_chart(equity: pd.Series, trades_df: pd.DataFrame) -> go.Figure:
    vals = equity.values
    peak = np.maximum.accumulate(vals) if len(vals) else vals
    dd = vals - peak

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.50, 0.22, 0.28],
        vertical_spacing=0.05,
        subplot_titles=["Cumulative P&L (₹)", "Drawdown (₹)", "Per-Trade P&L (₹)"],
    )
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values,
        fill="tozeroy", fillcolor="rgba(88,166,255,0.10)",
        line=dict(color=_BLUE, width=2),
        name="P&L",
        hovertemplate="<b>%{x}</b><br>₹%{y:,.0f}<extra></extra>",
    ), row=1, col=1)
    fig.add_hline(y=0, line_dash="dot", line_color=_MUTED, line_width=0.8, row=1, col=1)
    fig.add_trace(go.Scatter(
        x=equity.index, y=dd,
        fill="tozeroy", fillcolor="rgba(248,81,73,0.18)",
        line=dict(color=_RED, width=1),
        name="Drawdown",
        hovertemplate="<b>%{x}</b><br>₹%{y:,.0f}<extra></extra>",
    ), row=2, col=1)
    if not trades_df.empty:
        colors = [_GREEN if p >= 0 else _RED for p in trades_df["pnl"]]
        fig.add_trace(go.Bar(
            x=trades_df["entry_date"], y=trades_df["pnl"],
            marker_color=colors, name="Trade",
            hovertemplate="<b>%{x}</b><br>₹%{y:,.0f}<extra></extra>",
        ), row=3, col=1)
    fig.update_layout(
        height=620, showlegend=False,
        margin=dict(l=0, r=0, t=36, b=0),
        plot_bgcolor=_BG, paper_bgcolor=_BG,
        font=dict(color=_TEXT, size=12),
    )
    for i in (1, 2, 3):
        fig.update_xaxes(gridcolor=_GRID, zeroline=False, row=i, col=1)
        fig.update_yaxes(gridcolor=_GRID, zeroline=False, row=i, col=1)
    fig.update_annotations(font=dict(color=_MUTED, size=11))
    return fig


def _monthly_heatmap(trades_df: pd.DataFrame) -> go.Figure:
    df = trades_df.copy()
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df["year"]  = df["entry_date"].dt.year
    df["month"] = df["entry_date"].dt.month
    pivot = df.groupby(["year", "month"])["pnl"].sum().unstack(fill_value=0)
    mon_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    pivot.columns = [mon_labels[m - 1] for m in pivot.columns]
    zmax = max(abs(pivot.values.max()), abs(pivot.values.min()), 1)
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=list(pivot.columns),
        y=[str(y) for y in pivot.index],
        colorscale=[[0, _RED], [0.5, "#161b22"], [1, _GREEN]],
        zmid=0, zmin=-zmax, zmax=zmax,
        text=[[f"₹{v:,.0f}" for v in row] for row in pivot.values],
        texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="%{y} %{x}<br>₹%{z:,.0f}<extra></extra>",
        showscale=False,
    ))
    fig.update_layout(
        title=dict(text="Monthly P&L Heatmap", font=dict(color=_MUTED, size=12)),
        height=max(260, len(pivot) * 38 + 80),
        margin=dict(l=0, r=0, t=36, b=0),
        plot_bgcolor=_BG, paper_bgcolor=_BG,
        font=dict(color=_TEXT, size=11),
        xaxis=dict(side="top"),
    )
    return fig


def _exit_donut(trades_df: pd.DataFrame) -> go.Figure:
    counts = trades_df["exit_reason"].fillna("unknown").value_counts()
    palette = [_GREEN, _RED, _BLUE, _ORANGE, "#a371f7"]
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values,
        hole=0.55,
        marker_colors=palette[:len(counts)],
        textinfo="label+percent",
        textfont=dict(size=11, color=_TEXT),
        hovertemplate="%{label}: %{value} trades (%{percent})<extra></extra>",
    ))
    fig.update_layout(
        title=dict(text="Exit Reason", font=dict(color=_MUTED, size=12)),
        height=260,
        margin=dict(l=0, r=0, t=36, b=0),
        paper_bgcolor=_BG,
        font=dict(color=_TEXT),
        showlegend=False,
    )
    return fig


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Strategy Config")

    strategy_name = st.selectbox("Strategy", STRATEGY_NAMES)
    st.caption(STRATEGY_DESCRIPTIONS[strategy_name])

    st.markdown("---")
    st.markdown("**Date Range**")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("From", value=date(2020, 1, 1), min_value=date(2015, 1, 1), label_visibility="collapsed")
        st.caption("From")
    with col2:
        end_date = st.date_input("To", value=date(2026, 4, 24), max_value=date(2026, 4, 24), label_visibility="collapsed")
        st.caption("To")

    st.markdown("**Capital**")
    starting_capital = st.number_input(
        "Starting capital (₹)", min_value=10_000, max_value=10_00_00_000,
        value=5_00_000, step=50_000,
        help="Used to compute Return %, CAGR, and drawdown %.",
    )

    st.markdown("**Position Sizing**")
    lots = st.slider("Lots per trade", 1, 20, 1)
    lot_size_manual = st.number_input(
        "Lot size override (0 = auto)", min_value=0, max_value=500, value=0,
        help="0 = use historical NSE lot sizes. Set a fixed value to override.",
    )
    max_concurrent = st.slider("Max concurrent trades", 1, 5, 1)

    st.markdown("**Entry**")
    dte = st.slider("Max DTE at entry", 1, 30, 7)

    # ── Strategy-specific params ──────────────────────────────────────────────
    entry_weekday   = -1
    wing_width      = 100
    body_width      = 200
    otm_offset      = 1
    call_otm_offset = 1
    put_otm_offset  = 1
    call_spread_width = 100
    put_spread_width  = 100
    protection_width  = 200
    sword_direction   = "down"

    if strategy_name in ("Short Straddle", "Short Strangle"):
        weekday_opts = {"Any day": -1, "Mon": 0, "Tue": 1, "Wed": 2, "Thu": 3, "Fri": 4}
        entry_weekday = weekday_opts[st.selectbox("Entry weekday", list(weekday_opts.keys()))]

    if strategy_name == "Short Strangle":
        otm_offset = st.slider("OTM offset (strikes from ATM)", 1, 5, 1)

    if strategy_name in ("Iron Condor", "Iron Butterfly", "Batman"):
        if strategy_name != "Batman":
            pass
        wing_width = st.slider("Wing width (pts)", 50, 500, 100 if strategy_name == "Iron Condor" else 200, step=50)
        if strategy_name == "Iron Condor":
            otm_offset = st.slider("OTM offset (strikes)", 1, 5, 1)

    if strategy_name == "Double Plateau":
        body_width = st.slider("Body width — distance from spot to short strike (pts)", 100, 500, 200, step=50)
        wing_width = st.slider("Wing width — distance from short to long strike (pts)", 50, 300, 150, step=50)

    if strategy_name in ("Jade Lizard", "Reverse Jade Lizard"):
        call_otm_offset = st.slider("Call OTM offset (strikes)", 1, 5, 1)
        put_otm_offset  = st.slider("Put OTM offset (strikes)",  1, 5, 1)
        if strategy_name == "Jade Lizard":
            call_spread_width = st.slider("Call spread width (pts)", 50, 300, 100, step=50)
        else:
            put_spread_width = st.slider("Put spread width (pts)", 50, 300, 100, step=50)

    if strategy_name == "Sword Straddle":
        protection_width = st.slider("Protection wing width (pts)", 50, 500, 200, step=50)
        sword_direction = st.radio("Protected side", ["down", "up"],
                                   help="'down' = buy OTM put (bullish lean). 'up' = buy OTM call (bearish lean).")

    # ── Shared exit / cost / price params ────────────────────────────────────
    st.markdown("**Exit Rules**")
    target_pct = st.slider("Profit target % of premium", 10, 90, 50, step=5) / 100
    sl_mult    = st.slider(
        "Stop loss (× premium received)", 0.5, 5.0, 1.0, step=0.5,
        help=(
            "Exit when LOSS ≥ N × premium received.  \n"
            "1× → position must double in value to stop.  \n"
            "2× → must triple. Very loose with pure EOD data."
        ),
    )
    intraday_sl = st.toggle(
        "Intraday stop simulation",
        value=True,
        help=(
            "Uses each option's daily HIGH (for short legs) and LOW (for long legs) "
            "to detect if the stop loss would have triggered intraday — without needing "
            "minute data. Slightly conservative but much more realistic than EOD-only. "
            "Exit price is set to that day's HIGH."
        ),
    )

    st.markdown("**Costs**")
    transaction_cost = st.number_input(
        "Transaction cost per trade (₹)", min_value=0, max_value=10_000, value=200, step=50,
        help="Total round-trip: brokerage + STT + exchange charges.",
    )

    st.markdown("**Price Simulation**")
    _PRICE_OPTS = {
        "Open  (~9:15 AM)":      "open",
        "Settle (EOD ~3:30 PM)": "settle_price",
        "Close  (last traded)":  "close",
    }
    entry_price_col = _PRICE_OPTS[st.selectbox("Entry price", list(_PRICE_OPTS.keys()), index=0)]
    exit_price_col  = _PRICE_OPTS[st.selectbox("Exit price",  list(_PRICE_OPTS.keys()), index=1)]
    st.caption("⚠️ EOD data only. True intraday timing needs minute-level data.")

    st.markdown("")
    run_btn = st.button("▶  Run Backtest", use_container_width=True, type="primary")

# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown("## 📈 NIFTY Options Backtester")

# Payoff diagram — always visible, updates live with sidebar params
st.plotly_chart(
    _payoff_chart(
        strategy_name, wing_width, body_width, otm_offset,
        call_otm_offset, put_otm_offset, call_spread_width, put_spread_width,
        protection_width, sword_direction, dte,
    ),
    use_container_width=True,
)

st.divider()

st.info(
    "**EOD data — what's simulated vs real:**  \n"
    "Entry/exit prices are daily OHLC from NSE bhavcopy. "
    "**Intraday stop simulation** (toggle in sidebar) uses each option's daily HIGH/LOW "
    "to detect stops that would have triggered before EOD — no minute data needed, "
    "slightly conservative. For true intraday accuracy, minute-level data is required "
    "(see Shoonya/Finvasia free API or TrueData ₹500/month).",
    icon="ℹ️",
)

if "result" not in st.session_state:
    st.session_state.result = None

if run_btn:
    if start_date >= end_date:
        st.error("Start date must be before end date.")
    else:
        trades_df, equity = run_backtest(
            strategy_name, start_date, end_date,
            dte, target_pct, sl_mult,
            entry_weekday, wing_width, body_width,
            otm_offset, call_otm_offset, put_otm_offset,
            call_spread_width, put_spread_width,
            protection_width, sword_direction,
            entry_price_col, exit_price_col,
            lots, lot_size_manual, float(transaction_cost), max_concurrent,
            intraday_sl,
        )
        st.session_state.result = (trades_df, equity)

if st.session_state.result is not None:
    trades_df, equity = st.session_state.result

    if trades_df.empty:
        st.warning("No trades generated — try adjusting DTE, strikes, or date range.")
    else:
        stat_list = _stats(trades_df, equity, float(starting_capital), start_date, end_date)
        cols = st.columns(8)
        for col, (label, value, color) in zip(cols, stat_list):
            col.markdown(_card(label, value, color), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        st.plotly_chart(_equity_chart(equity, trades_df), use_container_width=True)

        col_l, col_r = st.columns([3, 2])
        with col_l:
            st.plotly_chart(_monthly_heatmap(trades_df), use_container_width=True)
        with col_r:
            st.plotly_chart(_exit_donut(trades_df), use_container_width=True)

        st.divider()

        st.markdown('<div class="section-header">Trade Log</div>', unsafe_allow_html=True)

        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            reasons = ["All"] + sorted(trades_df["exit_reason"].dropna().unique().tolist())
            exit_filter = st.selectbox("Exit reason", reasons, label_visibility="collapsed")
        with f2:
            min_pnl = st.number_input("Min P&L", value=float(trades_df["pnl"].min()) - 1, label_visibility="collapsed")
        with f3:
            max_pnl = st.number_input("Max P&L", value=float(trades_df["pnl"].max()) + 1, label_visibility="collapsed")

        filtered = trades_df.copy()
        if exit_filter != "All":
            filtered = filtered[filtered["exit_reason"] == exit_filter]
        filtered = filtered[(filtered["pnl"] >= min_pnl) & (filtered["pnl"] <= max_pnl)]

        st.caption(f"{len(filtered)} of {len(trades_df)} trades · filter: exit={exit_filter}, P&L ∈ [₹{min_pnl:,.0f}, ₹{max_pnl:,.0f}]")

        def _row_color(row):
            color = "color: #3fb950" if row["pnl"] > 0 else "color: #f85149"
            return [color if col == "pnl" else "" for col in row.index]

        st.dataframe(
            filtered.style.apply(_row_color, axis=1),
            use_container_width=True,
            height=380,
        )
        st.download_button(
            "⬇  Download CSV",
            data=filtered.to_csv(index=False),
            file_name=f"{strategy_name.lower().replace(' ', '_')}_trades.csv",
            mime="text/csv",
        )

else:
    st.info(
        "Configure the strategy in the sidebar and click **▶ Run Backtest** "
        "to see historical P&L, drawdown, monthly heatmap, and trade log.  \n"
        "The payoff diagram above updates live as you adjust parameters.",
        icon="💡",
    )
