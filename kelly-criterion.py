# Code from "The Kelly criterion: why 10% a trade grows fastest and 20% loses money" by Caio Marchesani
# https://caiomarchesani.com/articles/kelly-criterion/

"""The Kelly criterion: the growth rate of repeated bets, the fraction that maximises it,
and what happens when the edge is only an estimate. Needs numpy. Nothing is downloaded."""
import numpy as np

P, B = 0.55, 1.0                 # the trader in "Can you teach me how to trade?": wins 55%, wins and losses equal
TRADES, YEARS = 250, 10_000


def growth(f, p=P, b=B):
    """Log growth per trade when a fraction f of the account is risked: lose f, or win b times f."""
    return p * np.log1p(b * f) + (1 - p) * np.log1p(-f)


def kelly(p, b=1.0):
    """The fraction that maximises growth(): the edge, p*b - q, divided by the odds b."""
    return p - (1 - p) / b


# 1. The formula for the 55% trader
f_star, g_star = kelly(P, B), growth(kelly(P, B))
lo, hi = f_star, 0.99            # where growth falls back to zero, by bisection
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if growth(mid) > 0 else (lo, mid)
f_zero = lo
print(f"win rate {P:.0%}, even payoffs: Kelly fraction {f_star:.1%}, growth {100 * g_star:.4f}% a trade, "
      f"{np.expm1(TRADES * g_star):+.0%} over {TRADES} trades; growth is zero again at {f_zero:.1%}")
print(f"half Kelly keeps {growth(f_star / 2) / g_star:.1%} of the growth rate, one and a half times Kelly {growth(1.5 * f_star) / g_star:.1%}, "
      f"twice Kelly {growth(2 * f_star) / g_star:+.1%}")
edge, var = P * B - (1 - P), P * B ** 2 + (1 - P) - (P * B - (1 - P)) ** 2
print(f"mean of one bet {edge:.2f}, variance {var:.2f}: mean / variance = {edge / var:.3f}; "
      f"parabola f*mean - f^2*variance/2 at 5%, 10%, 20%: "
      + ", ".join(f"{100 * (f * edge - f * f * var / 2):+.3f}%" for f in (0.05, 0.10, 0.20)))

# 2. The same 10,000 simulated years as the earlier article (its seed, its draws), set against the formula
rng = np.random.default_rng(1275)
wins = rng.random((YEARS, TRADES)) < P
w_med = int(np.median(wins.sum(axis=1)))
print(f"\nwins in a simulated year: median {w_med} of {TRADES}, mean {wins.sum(axis=1).mean():.1f}")
print("  risk   growth a trade   formula, median wins   simulated median   fall of 20%   fall of 50%   ending down")
rows = {}
for risk in (0.01, 0.02, 0.025, 0.05, 0.10, 0.15, 0.20):
    equity = np.cumprod(np.where(wins, 1 + risk, 1 - risk), axis=1)
    peak = np.maximum.accumulate(np.maximum(equity, 1), axis=1)
    worst = (equity / peak).min(axis=1) - 1
    by_formula = (1 + risk) ** w_med * (1 - risk) ** (TRADES - w_med) - 1
    rows[risk] = (np.median(equity[:, -1]) - 1, (worst <= -0.2).mean(), (worst <= -0.5).mean(), (equity[:, -1] < 1).mean())
    print(f"{risk:6.1%}        {100 * growth(risk):+.4f}%                {by_formula:+6.0%}             {rows[risk][0]:+6.0%}"
          f"          {rows[risk][1]:4.0%}          {rows[risk][2]:4.0%}          {rows[risk][3]:4.0%}")

# 3. Four payoff shapes with the same Kelly fraction
print("\n  win : loss   break-even win rate   win rate   edge a unit risked   Kelly   growth a trade   over 250 trades")
for name, b, p in (("2 : 1", 2.0, 0.40), ("1 : 1", 1.0, 0.55), ("1 : 2", 0.5, 0.70), ("1 : 9", 1 / 9, 0.91)):
    f = kelly(p, b)
    print(f"      {name}                 {1 / (1 + b):4.0%}       {p:4.0%}                {p * b - (1 - p):+.3f}   {f:5.1%}"
          f"         {100 * growth(f, p, b):.4f}%            {np.expm1(TRADES * growth(f, p, b)):>+7.0%}")

# 4. The edge as an estimate: 100,000 traders who each measure their win rate on n trades, then bet the Kelly it implies
rng2 = np.random.default_rng(1956)
print("\n trades seen   error on win rate   Kelly estimate, 5th to 95th   no bet   beyond zero growth   growth kept: full   half   quarter")
est = {}
for n in (50, 250, 1000, 4000):
    p_hat = rng2.binomial(n, P, size=100_000) / n
    f_hat = np.clip(2 * p_hat - 1, 0, None)
    est[n] = f_hat
    kept = [growth(c * f_hat).mean() / g_star for c in (1, 0.5, 0.25)]
    print(f"{n:12,}          {100 * np.sqrt(P * (1 - P) / n):4.1f} points          {np.percentile(f_hat, 5):5.1%} to {np.percentile(f_hat, 95):5.1%}"
          f"       {np.mean(f_hat == 0):4.0%}                {np.mean(f_hat > f_zero):4.1%}                {kept[0]:+5.0%}   {kept[1]:+4.0%}      {kept[2]:+4.0%}")
print(f"knowing the true 55%: full Kelly keeps 100%, half {growth(f_star / 2) / g_star:.0%}, quarter {growth(f_star / 4) / g_star:.0%}")

# 5. The market form, on the figures of "Value at risk in practice": the S&P 500 on 6 November 2026
SIGMA_DAY, Z99, BROKEN = 0.856, 2.326, 1.42      # % a day over 250 days; the 99% point of the normal curve; average loss on a broken day, in VaRs
sigma_year = SIGMA_DAY * np.sqrt(252)
variance = sigma_year ** 2 / 100                 # % a year
print(f"\nS&P 500: {SIGMA_DAY}% a day is {sigma_year:.1f}% a year, variance {variance:.2f}% a year; one-day 99% VaR when fully invested {Z99 * SIGMA_DAY:.2f}%")
print(" expected above cash   Kelly size, in accounts   one-day 99% VaR   at 1.42 VaRs   at 1.5 VaRs   VaR at half Kelly")
for mu in (1.0, 2.0, 3.0, 5.0, 8.0):
    size = mu / variance
    var = size * Z99 * SIGMA_DAY
    print(f"       {mu:.0f}% a year                    {size:5.2f}            {var:5.1f}%        {BROKEN * var:5.1f}%        {1.5 * var:5.1f}%               {var / 2:5.1f}%")
