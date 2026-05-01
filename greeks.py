"""Black-Scholes pricing, Greeks, and implied volatility."""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S: float, K: float, T: float, r: float, sigma: float, opt: str) -> float:
    """Black-Scholes option price. opt: 'CE' or 'PE'."""
    if T <= 0 or sigma <= 0:
        return max(0.0, (S - K) if opt == "CE" else (K - S))
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if opt == "CE":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, opt: str) -> dict:
    """Returns delta, gamma, theta (per day), vega (per 1% move in vol)."""
    if T <= 0 or sigma <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (S * sigma * np.sqrt(T))
    vega = S * pdf_d1 * np.sqrt(T) / 100
    if opt == "CE":
        delta = norm.cdf(d1)
        theta = (
            -S * pdf_d1 * sigma / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (
            -S * pdf_d1 * sigma / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365
    return {"delta": delta, "gamma": gamma, "theta": theta, "vega": vega}


def implied_volatility(
    price: float, S: float, K: float, T: float, r: float, opt: str
) -> float:
    """Compute IV using Brent's method. Returns NaN if it can't converge."""
    if T <= 0 or price <= 0:
        return np.nan
    intrinsic = max(0.0, (S - K) if opt == "CE" else (K - S))
    if price < intrinsic - 1e-4:
        return np.nan
    try:
        return brentq(
            lambda sigma: bs_price(S, K, T, r, sigma, opt) - price,
            1e-4,
            10.0,
            xtol=1e-5,
            maxiter=200,
        )
    except (ValueError, RuntimeError):
        return np.nan


def add_iv_to_chain(chain, spot: float, r: float = 0.065) -> None:
    """Adds an 'iv' column to the chain DataFrame in place."""
    import pandas as pd

    def _iv(row):
        T = row["dte"] / 365.0
        return implied_volatility(row["settle_price"], spot, row["strike"], T, r, row["option_type"])

    chain["iv"] = chain.apply(_iv, axis=1)
