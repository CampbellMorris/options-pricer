"""
Day 1: Black-Scholes pricer for European calls and puts.

Inputs (same names you'll see in every textbook):
    S     = current stock price
    K     = strike price
    T     = time to expiration, in YEARS (30 days = 30/365)
    r     = risk-free interest rate, as a decimal (5% = 0.05)
    sigma = volatility, as a decimal (20% = 0.20)

Run it:  python black_scholes.py
"""

import numpy as np
from scipy.stats import norm


def d1_d2(S, K, T, r, sigma):
    """The two helper terms that show up in every Black-Scholes formula."""
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def bs_call(S, K, T, r, sigma):
    """Price of a European call: the right to BUY at K."""
    d1, d2 = d1_d2(S, K, T, r, sigma)
    # norm.cdf is N(x), the standard normal cumulative distribution
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put(S, K, T, r, sigma):
    """Price of a European put: the right to SELL at K."""
    d1, d2 = d1_d2(S, K, T, r, sigma)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def check_put_call_parity(S, K, T, r, sigma):
    """
    Put-call parity: C - P = S - K*e^(-rT).
    This must hold for ANY correct pricer, so it's your first sanity check.
    """
    C = bs_call(S, K, T, r, sigma)
    P = bs_put(S, K, T, r, sigma)
    lhs = C - P
    rhs = S - K * np.exp(-r * T)
    return lhs, rhs, abs(lhs - rhs) < 1e-10


if __name__ == "__main__":
    # Textbook test case: answer should be call ~10.4506, put ~5.5735
    S, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20

    C = bs_call(S, K, T, r, sigma)
    P = bs_put(S, K, T, r, sigma)
    print(f"Call price: {C:.4f}   (expected ~10.4506)")
    print(f"Put price:  {P:.4f}   (expected ~5.5735)")

    lhs, rhs, ok = check_put_call_parity(S, K, T, r, sigma)
    print(f"Put-call parity: C-P = {lhs:.6f}, S-Ke^(-rT) = {rhs:.6f} -> {'PASS' if ok else 'FAIL'}")

    # Build intuition: how does the call price move as volatility rises?
    print("\nVolatility vs call price (everything else fixed):")
    for vol in [0.10, 0.20, 0.30, 0.40, 0.50]:
        print(f"  sigma = {vol:.0%}  ->  call = {bs_call(S, K, T, r, vol):.2f}")
