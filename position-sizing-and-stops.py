# Code from "Position sizing: from a risk budget to shares, contracts and pounds a point" by Caio Marchesani
# https://caiomarchesani.com/articles/position-sizing-and-stops/

import numpy as np
import pandas as pd
import yfinance as yf

END = "2026-11-07"          # data to the close of 6 November 2026
BUDGET, K, HORIZON = 1000, 2, 20

def ohlc(ticker, start):
    df = yf.download(ticker, start=start, end=END, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(ticker, axis=1, level=1)
    return df[["Open", "High", "Low", "Close"]].dropna()

def wilder_atr(df, n=14):
    h, l, c = (df[k].to_numpy() for k in ("High", "Low", "Close"))
    tr = np.full(len(df), np.nan)
    tr[1:] = np.maximum.reduce([h[1:] - l[1:], abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])])
    atr = np.full(len(df), np.nan)
    atr[n] = tr[1:n + 1].mean()
    for i in range(n + 1, len(df)):
        atr[i] = ((n - 1) * atr[i - 1] + tr[i]) / n
    return atr

def size_line(day, label, stop, per_point, price):
    risk_each = stop * per_point
    n = int(BUDGET // risk_each)
    print(f"  {day}  {label:<28}{stop:>8.2f}{risk_each:>11.2f}{n:>6}{n * risk_each:>10.2f}{n * per_point * price:>10.0f}")

def stop_test(df, atr, side):
    """Each close from 1994 is an entry with a stop K ATRs away. The stop is filled at
    its own level, unless a session opens beyond it: then it is filled at that open."""
    o, h, l, c = (df[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
    first = df.index.searchsorted(pd.Timestamp("1994-01-01"))
    sign = 1 if side == "long" else -1
    rows = []
    for t in range(first, len(df) - HORIZON):
        d = K * atr[t]
        stop = c[t] - sign * d
        for j in range(t + 1, t + HORIZON + 1):
            if (l[j] <= stop) if side == "long" else (h[j] >= stop):
                jumped = (o[j] <= stop) if side == "long" else (o[j] >= stop)
                fill = o[j] if jumped else stop
                rows.append((t, j, sign * (c[t] - fill) / d, jumped))
                break
    return pd.DataFrame(rows, columns=["entry", "exit", "R", "jumped"]), len(df) - HORIZON - first

spx, spy = ohlc("^GSPC", "1989-12-01"), ohlc("SPY", "1993-01-29")
gold, wti = ohlc("GC=F", "2024-01-01"), ohlc("CL=F", "2024-01-01")
a_spx, a_spy, a_gold, a_wti = (wilder_atr(x) for x in (spx, spy, gold, wti))

print(f"${BUDGET:,} at risk, stop {K} ATRs away")
print(f"  {'day':<12}{'instrument':<28}{'stop':>8}{'risk each':>11}{'units':>6}{'at risk':>10}{'exposure':>10}")
for day in ("2025-02-19", "2025-04-10", "2026-11-06"):
    i, j = spx.index.get_loc(day), spy.index.get_loc(day)
    size_line(day, "S&P 500 ETF share (SPY)", K * a_spy[j], 1, spy.Close.iloc[j])
    size_line(day, "Micro E-mini S&P 500, $5", K * a_spx[i], 5, spx.Close.iloc[i])
day = "2026-11-06"
size_line(day, "E-mini S&P 500, $50", K * a_spx[-1], 50, spx.Close.iloc[-1])
size_line(day, "Micro gold, 10 oz", K * a_gold[-1], 10, gold.Close.iloc[-1])
size_line(day, "Micro WTI, 100 barrels", K * a_wti[-1], 100, wti.Close.iloc[-1])

s0 = spx.index.searchsorted(pd.Timestamp("1991-01-01"))
share = a_spx[s0:] / spx.Close.to_numpy()[s0:]
lev = 0.01 / (K * share)
hi, lo = lev.argmax(), lev.argmin()
print(f"\nExposure as a multiple of the account, 1% at risk, S&P 500, {len(lev)} days from 1991")
print(f"  median {np.median(lev):.2f}; 5th to 95th percentile {np.percentile(lev, 5):.2f} to {np.percentile(lev, 95):.2f};"
      f" above 1.0 on {np.mean(lev > 1):.2%} of days; last day {lev[-1]:.2f}")
print(f"  highest {lev[hi]:.2f} on {spx.index[s0 + hi]:%Y-%m-%d} (ATR {share[hi]:.2%} of the close);"
      f" lowest {lev[lo]:.2f} on {spx.index[s0 + lo]:%Y-%m-%d} (ATR {share[lo]:.2%})")

print(f"\nStops {K} ATRs from the close, followed for {HORIZON} sessions. R = loss / planned loss")
print(f"  {'series':<8}{'side':<7}{'entries':>8}{'stopped':>9}{'jumped':>8}{'share':>8}{'median R':>10}{'over 1.5R':>11}{'worst R':>9}")
for name, df, atr in (("SPY", spy, a_spy), ("^GSPC", spx, a_spx)):
    for side in ("long", "short"):
        f, entries = stop_test(df, atr, side)
        g = f[f.jumped]
        w = f.loc[f.R.idxmax()]
        print(f"  {name:<8}{side:<7}{entries:>8}{len(f):>9}{len(g):>8}{len(g) / len(f):>8.1%}{g.R.median():>10.2f}"
              f"{(f.R > 1.5).sum():>11}{w.R:>9.2f}  {df.index[int(w.entry)]:%Y-%m-%d} to {df.index[int(w.exit)]:%Y-%m-%d}")
        if name == "SPY" and side == "long":
            e, x = int(w.entry), int(w.exit)
            detail = (f"  worst SPY long: close {df.Close.iloc[e]:.2f}, ATR {atr[e]:.2f}, stop {df.Close.iloc[e] - K * atr[e]:.2f},"
                      f" low the session before the exit {df.Low.iloc[x - 1]:.2f}, open on the exit day {df.Open.iloc[x]:.2f}")
            edges = [1.0, 1.1, 1.25, 1.5, 2.0, np.inf]
            counts = np.histogram(g.R, bins=edges)[0]
            bands = "  SPY long stops the open jumped, by loss: " + ", ".join(
                f"{a:.2f} to {b:.2f}R {n}" if np.isfinite(b) else f"{a:.2f}R or more {n}" for a, b, n in zip(edges, edges[1:], counts))
print(detail)
print(bands)
