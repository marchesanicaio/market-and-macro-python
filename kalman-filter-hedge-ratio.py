# Code from "The Kalman filter on one hedge ratio: from Apollo to Shell and BP" by Caio Marchesani
# https://caiomarchesani.com/articles/kalman-filter-hedge-ratio/

import numpy as np
import pandas as pd
import yfinance as yf

raw = yf.download(["SHEL.L", "BP.L"], start="2010-01-01", end="2026-11-18",
                  auto_adjust=False, actions=True, progress=False)
close = raw["Close"].dropna()                     # pence a share
paid = raw["Dividends"].loc[close.index].fillna(0)        # pence a share, on the ex-dividend date
ret = 100 * ((close + paid) / close.shift() - 1).dropna()    # daily returns with dividends, per cent
y, x, dates = ret["SHEL.L"].to_numpy(), ret["BP.L"].to_numpy(), ret.index
n = len(y)
day = lambda i: dates[i].strftime("%d %b %Y")


def kalman(y, x, q, r=1.0, beta=1.0, p=1e6):
    """Shell = beta * BP + noise, with beta a random walk.
    For each day: the ratio held, its variance, the hedged return, the variance
    expected of it, the ratio after the update and the variance of that."""
    out = np.empty((6, len(y)))
    for t in range(len(y)):
        p += q                                # predict: the ratio may have moved since yesterday
        s = x[t] ** 2 * p + r                 # variance expected of today's hedged return
        e = y[t] - beta * x[t]                # today's hedged return
        k = p * x[t] / s                      # gain
        out[:4, t] = beta, p, e, s
        beta += k * e                         # update the ratio
        p *= 1 - k * x[t]                     # and how sure we are of it
        out[4:, t] = beta, p
    return out


def fit(y, x):
    """Maximum likelihood for Q and R. R scales out, so the search is over Q/R alone."""
    def score(log_ratio):
        _, _, e, f, _, _ = kalman(y, x, 10.0 ** log_ratio)
        e, f = e[1:], f[1:]                   # day one only sets the starting point
        r = np.mean(e ** 2 / f)
        return -0.5 * (len(e) * (np.log(2 * np.pi * r) + 1) + np.log(f).sum()), r
    best, width = -4.0, 4.0
    for _ in range(4):
        grid = best + width * np.linspace(-1, 1, 17)
        best, width = max(grid, key=lambda g: score(g)[0]), width / 8
    r = score(best)[1]
    return 10.0 ** best * r, r


def half_life(q, r, xs):
    """Trading days for an old day's weight to halve, once the filter has settled."""
    info = (xs ** 2).mean() / r               # what a typical day tells you about the ratio
    p = (info * q + np.sqrt((info * q) ** 2 + 4 * info * q)) / (2 * info)
    return np.log(0.5) / np.log(1 / (1 + info * p))


def slope(xs, ys):
    return ((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum()


def rolling(y, x, window):
    """Regression slope of Shell on BP over the previous `window` days, today excluded."""
    b = np.full(len(y), np.nan)
    for t in range(window, len(y)):
        b[t] = slope(x[t - window:t], y[t - window:t])
    return b


def row(t):
    return (f"{day(t)}  {x[t]:+6.2f}  {y[t]:+7.2f}  {held[t]:6.3f}  {np.sqrt(p0[t]):5.3f}  {hedged[t]:+8.2f}  "
            f"{1 - R / var[t]:6.3f}  {after[t]:6.3f}  {np.sqrt(p1[t]):5.3f}")


# 1. Fit the two noise settings on 2010-2014 only, then run the filter over everything
train = dates < "2015-01-01"
Q, R = fit(y[train], x[train])
held, p0, hedged, var, after, p1 = kalman(y, x, Q, R)
fixed = slope(x[train], y[train])
half = half_life(Q, R, x[train])
same = int(round(2 * half / np.log(2)))           # flat window whose days have the same average age
Q2, R2 = fit(y[~train], x[~train])
print(f"{n:,} daily returns, {day(0)} to {day(n - 1)}; correlation {np.corrcoef(x, y)[0, 1]:.2f}")
print(f"fitted on 2010-2014 ({train.sum():,} days): Q = {Q:.6f}, R = {R:.3f}; the ratio moves about "
      f"{np.sqrt(Q):.3f} a day, the hedged return about {np.sqrt(R):.2f}% a day")
print(f"an old day's weight halves every {half:.0f} trading days, the same average age as a {same}-day window; "
      f"with Q / 10 every {half_life(Q / 10, R, x[train]):.0f} days, with Q / 100 every "
      f"{half_life(Q / 100, R, x[train]):.0f}")
print(f"fitted on 2015 onwards instead: every {half_life(Q2, R2, x[~train]):.0f} days; "
      f"fixed ratio over 2010-2014: {fixed:.2f}")

# 2. The last five days, step by step
head = "day            BP %  Shell %    held    +/-  hedged %  weight   after    +/-"
print("\n" + head)
for t in range(n - 5, n):
    print(row(t))
t = n - 5
print(f"first of them by hand: variance {p1[t - 1]:.4f} + Q = {p0[t]:.4f}, expected variance {var[t]:.3f}, "
      f"gain {p0[t] * x[t] / var[t]:.4f}, variance after {p1[t]:.4f}")

# 3. The ratio each method held, and the day they disagreed most
r252, r60, rsame = rolling(y, x, 252), rolling(y, x, 60), rolling(y, x, same)
i0 = max(252, same)
print(f"\nratio held, {day(i0)} onwards:")
for name, b in (("Kalman", held), (f"{same}-day", rsame), ("252-day", r252)):
    lo, hi = i0 + np.argmin(b[i0:]), i0 + np.argmax(b[i0:])
    print(f"  {name:8} lowest {b[lo]:.2f} ({day(lo)}), highest {b[hi]:.2f} ({day(hi)}), latest {b[-1]:.2f}")
g = i0 + np.argmax(np.abs(held - r252)[i0:])
print(f"  widest gap, Kalman against 252-day: {held[g]:.2f} against {r252[g]:.2f} on {day(g)}; the day before:")
print("  " + row(g - 1) + f"   252-day {r252[g - 1]:.2f} to {r252[g]:.2f}")
print(f"  the filter expected a hedged return of +/- {np.sqrt(var[g - 1]):.2f}% that day")
w = (1 - R / var)[~train]
big = np.flatnonzero(~train)[np.argmax(w)]
print(f"weights since 2015: median {np.median(w):.3f}, below 0.01 on {(w < 0.01).mean():.0%} of days, "
      f"largest {w.max():.2f} on {day(big)} (BP {x[big]:+.1f}%, ratio {held[big]:.2f} to {after[big]:.2f}); median +/- on the ratio "
      f"{np.median(np.sqrt(p0[~train])):.2f}")

# 4. Does it hedge better? Each method's ratio was set the day before
methods = {"no hedge": 0 * y, "one for one": 0 * y + 1, "fixed, 2010-2014": 0 * y + fixed,
           "252-day window": r252, "60-day window": r60, f"{same}-day window": rsame,
           "Kalman": held, "Kalman, Q / 10": kalman(y, x, Q / 10, R)[0],
           "Kalman, Q / 100": kalman(y, x, Q / 100, R)[0]}
periods = (("2015", "2019"), ("2020", "2021"), ("2022", "2026"), ("2015", "2026"))
print("\nvolatility of the hedged position, % a year:")
print(" " * 20 + "".join(f"{a + '-' + b:>11}" for a, b in periods))
for name, b in methods.items():
    vols = [np.std((y - b * x)[(dates >= a) & (dates < str(int(c) + 1))], ddof=1) * np.sqrt(252)
            for a, c in periods]
    print(f"  {name:18}" + "".join(f"{v:11.2f}" for v in vols))

# 5. Does the filter know how wrong it can be?
z = np.abs(hedged / np.sqrt(var))[~train]
print(f"\nhedged returns beyond 2, 3 and 4 predicted standard deviations, 2015 onwards: "
      f"{(z > 2).mean():.1%}, {(z > 3).mean():.1%}, {(z > 4).mean():.1%} (normal: 4.6%, 0.3%, 0.006%)")
