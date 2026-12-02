# Code from "Black-Scholes is the heat equation: a call option priced as heat in a bar" by Caio Marchesani
# https://caiomarchesani.com/articles/black-scholes-heat-equation/

from math import ceil, erf, exp, log, pi, sqrt

import numpy as np


def N(z):
    return 0.5 * (1 + erf(z / sqrt(2)))


def bs_call(S, K, T, r, sigma):
    """The Black-Scholes formula, for comparison."""
    d1 = (log(S / K) + (r + sigma ** 2 / 2) * T) / (sigma * sqrt(T))
    return S * N(d1) - K * exp(-r * T) * N(d1 - sigma * sqrt(T))


def as_bar(K, T, r, sigma, points):
    """The option rewritten as a bar: grid, starting temperature, heating time."""
    k = 2 * r / sigma ** 2
    tau = 0.5 * sigma ** 2 * T
    half = 10 * sigma * sqrt(T)              # long enough that the ends do not matter
    x = np.linspace(-half, half, points)     # x = ln(S/K), so the strike sits at x = 0
    u0 = np.maximum(np.exp((k + 1) * x / 2) - np.exp((k - 1) * x / 2), 0)
    return k, tau, x, u0


def in_money(S, K, k, tau, x, u):
    """Undo the substitutions: the temperature at ln(S/K), back in money."""
    x0 = log(S / K)
    return K * exp(-(k - 1) * x0 / 2 - (k + 1) ** 2 * tau / 4) * np.interp(x0, x, u)


def grid_call(S, K, T, r, sigma, points=801):
    """Step Fourier's equation forward from the payoff."""
    k, tau, x, u = as_bar(K, T, r, sigma, points)
    dx = x[1] - x[0]
    steps = ceil(tau / (0.4 * dx ** 2))      # keeps lambda below one half
    lam = tau / steps / dx ** 2
    for n in range(1, steps + 1):
        u[1:-1] += lam * (u[2:] - 2 * u[1:-1] + u[:-2])
        t = tau * n / steps
        u[0] = 0.0                           # far below the strike: worthless
        u[-1] = (exp((k + 1) * x[-1] / 2 + (k + 1) ** 2 * t / 4)
                 - exp((k - 1) * x[-1] / 2 + (k - 1) ** 2 * t / 4))
    return in_money(S, K, k, tau, x, u), steps


def average_call(S, K, T, r, sigma, points=4001):
    """Fourier's own solution: average the starting temperatures with bell-curve weights."""
    k, tau, x, u0 = as_bar(K, T, r, sigma, points)
    weights = np.exp(-(log(S / K) - x) ** 2 / (4 * tau)) / sqrt(4 * pi * tau)
    u_now = np.full_like(x, np.sum(weights * u0) * (x[1] - x[0]))
    return in_money(S, K, k, tau, x, u_now)


# The one-month call on a £100 share
S, K, T, r, sigma = 100, 100, 30 / 365, 0.04, 0.20
exact = bs_call(S, K, T, r, sigma)
print(f"£100 call: k = {2 * r / sigma ** 2:.0f}, heating time {0.5 * sigma ** 2 * T:.5f}")
print(f"  formula £{exact:.4f}; bell-curve average £{average_call(S, K, T, r, sigma):.4f}")
for points in (51, 101, 201, 401, 801, 1601):
    value, steps = grid_call(S, K, T, r, sigma, points)
    print(f"  {points:5,} points, {steps:5,} time steps: £{value:.4f}, {100 * (value - exact):+.2f}p from the formula")
print("  at 10% and 30% volatility: " + ", ".join(f"£{grid_call(S, K, T, r, v)[0]:.2f}" for v in (0.10, 0.30)))

# Time decay, and how much of it is the curvature term
for days in (30, 10, 2):
    t = days / 365
    d1 = (log(S / K) + (r + sigma ** 2 / 2) * t) / (sigma * sqrt(t))
    gamma = exp(-d1 ** 2 / 2) / sqrt(2 * pi) / (S * sigma * sqrt(t))
    curvature = 0.5 * sigma ** 2 * S ** 2 * gamma
    theta = curvature + r * K * exp(-r * t) * N(d1 - sigma * sqrt(t))
    print(f"  {days:2} days left: theta {100 * theta / 365:.1f}p a day, of which curvature {100 * curvature / 365:.1f}p")

# The Bitcoin call from the worked example
S, K = 93491, 100000
print("Bitcoin call:")
for v in (0.40, 0.4525, 0.50, 0.60):
    print(f"  at {v:.2%}: heating time {0.5 * v ** 2 * T:.4f}, grid ${grid_call(S, K, T, r, v, 1601)[0]:,.0f}, "
          f"formula ${bs_call(S, K, T, r, v):,.0f}")
print(f"  heating time against the share's: {(0.4525 / sigma) ** 2:.1f} times, "
      f"or {30 * (0.4525 / sigma) ** 2:.0f} days at 20%")
