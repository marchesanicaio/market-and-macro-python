# Code from "Price data and returns: what is in a price file, and what to do with it first" by Caio Marchesani
# https://caiomarchesani.com/articles/price-data-and-returns/

import numpy as np
import pandas as pd
import yfinance as yf

END = "2026-11-21"        # data to the close of Friday 20 November 2026


def daily(ticker, start, end=END):
    df = yf.download(ticker, start=start, end=end, auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(ticker, axis=1, level=1)
    return df.dropna(subset=["Close"])


def pct(x):
    return f"{100 * x:+.2f}%"


spy = daily("SPY", "1993-01-29")
d, row = spy.index[-1], spy.iloc[-1]
print(f"SPY, {d:%d %b %Y}: open {row['Open']:.2f}  high {row['High']:.2f}  low {row['Low']:.2f}"
      f"  close {row['Close']:.2f}  adj close {row['Adj Close']:.2f}  volume {row['Volume']:,.0f}")

# A split. Yahoo divides every earlier price by the ratio, so its file never shows the fall.
splits = yf.Ticker("NVDA").splits
split_day, ratio = splits.index[splits.index.year == 2024][0].date(), splits[splits.index.year == 2024].iloc[0]
nvda = daily("NVDA", "2024-06-05", "2024-06-12")
print(f"\nNVDA split {ratio:.0f} for 1 on {split_day}")
for day, r in nvda.iterrows():
    traded = r["Close"] * (ratio if day.date() < split_day else 1)
    print(f"  {day:%Y-%m-%d}  close in the file {r['Close']:8.2f}  price that traded {traded:8.2f}")

# A dividend. On the ex-date the close drops by about the dividend; the adjusted close does not.
EX = "2026-09-18"
i = spy.index.get_loc(EX)
before, on = spy.iloc[i - 1], spy.iloc[i]
print(f"\nSPY ex-dividend {EX}: close {before['Close']:.2f} -> {on['Close']:.2f} ({pct(on['Close'] / before['Close'] - 1)}),"
      f" adjusted {before['Adj Close']:.2f} -> {on['Adj Close']:.2f} ({pct(on['Adj Close'] / before['Adj Close'] - 1)})")

# Price return against total return
years = (spy.index[-1] - spy.index[0]).days / 365.25
print(f"\nSPY {spy.index[0]:%d %b %Y} to {spy.index[-1]:%d %b %Y}, {years:.1f} years")
for col in ("Close", "Adj Close"):
    g = spy[col].iloc[-1] / spy[col].iloc[0]
    print(f"  {col:<10} x{g:6.2f}   {100 * (g ** (1 / years) - 1):.2f}% a year")
spx, spxtr = daily("^GSPC", "1988-01-01"), daily("^SP500TR", "1988-01-01")
for name, s in (("S&P 500 price index", spx.Close), ("S&P 500 total return", spxtr.Close)):
    print(f"  {name:<21} {s.iloc[0]:9.2f} -> {s.iloc[-1]:9.2f}   x{s.iloc[-1] / s.iloc[0]:.2f}")

# Five closes by hand
last5 = spy.Close.iloc[-5:]
r = last5.pct_change().dropna()
print("\nFive SPY closes")
print(f"  {last5.index[0]:%a %d %b}  {last5.iloc[0]:.2f}")
for day, x in r.items():
    print(f"  {day:%a %d %b}  {last5[day]:.2f}  {pct(x)}")
print(f"  sum of the four returns {pct(r.sum())}; actual change {pct(last5.iloc[-1] / last5.iloc[0] - 1)}")

# Daily returns do not add up
y = spx.Close.loc["2010-12-31":"2011-12-30"]
ry = y.pct_change().dropna()
print(f"\nS&P 500 in 2011: {y.iloc[0]:.2f} -> {y.iloc[-1]:.2f} ({pct(y.iloc[-1] / y.iloc[0] - 1)});"
      f" {len(ry)} daily returns, {(ry > 0).sum()} up, summing to {pct(ry.sum())}")
p = spx.Close.loc["1990-01-01":]
rd = p.pct_change().dropna()
yrs = (p.index[-1] - p.index[0]).days / 365.25
mean, sd = rd.mean(), rd.std()
geo = (p.iloc[-1] / p.iloc[0]) ** (1 / len(rd)) - 1
print(f"S&P 500 from {p.index[0]:%d %b %Y}: {len(rd)} daily returns, mean {100 * mean:.4f}%, compound {100 * geo:.4f}%,"
      f" standard deviation {100 * sd:.2f}%, half its square {100 * sd ** 2 / 2:.4f}%")
print(f"  mean x 252 {100 * mean * 252:.2f}% a year; actual growth {100 * ((p.iloc[-1] / p.iloc[0]) ** (1 / yrs) - 1):.2f}% a year")

# Trap 1: holidays. New York and London in 2025
ftse = daily("^FTSE", "2025-01-01", "2026-01-01")
us, uk = set(spx.loc["2025"].index), set(ftse.index)
print(f"\n2025: S&P 500 {len(us)} sessions, FTSE 100 {len(uk)}, both open {len(us & uk)}")
print("  New York open, London shut:", ", ".join(f"{x:%d %b}" for x in sorted(us - uk)))
print("  London open, New York shut:", ", ".join(f"{x:%d %b}" for x in sorted(uk - us)))

# Trap 2: the roll in a continuous futures series
cont, dec = daily("CL=F", "2026-10-19", "2026-10-23"), daily("CLZ26.NYM", "2026-10-19", "2026-10-23")
print("\nWTI   continuous (CL=F)   December 2026 (CLZ26)")
if dec.empty:   # Yahoo stopped serving the contract when it expired on 20 November 2026
    dec = pd.DataFrame({"Close": [98.54, 97.82, 97.15, 99.47]}, index=cont.index)
    print("  (December contract no longer on Yahoo: its closes as read there on 23 November 2026)")
for day in cont.index:
    print(f"  {day:%d %b}  {cont.Close[day]:8.2f}  {dec.Close[day]:8.2f}")
a, b = cont.index[1], cont.index[2]
print(f"  {b:%d %b}: continuous {pct(cont.Close[b] / cont.Close[a] - 1)}, December contract {pct(dec.Close[b] / dec.Close[a] - 1)}")

# Trap 3: a price at or below zero
w = daily("CL=F", "2020-04-17", "2020-04-22").Close
print("\nWTI front month, April 2020")
with np.errstate(invalid="ignore"):
    for k in range(len(w)):
        if k == 0:
            print(f"  {w.index[k]:%d %b}  {w.iloc[k]:7.2f}")
        else:
            simple, log = w.iloc[k] / w.iloc[k - 1] - 1, np.log(w.iloc[k] / w.iloc[k - 1])
            print(f"  {w.index[k]:%d %b}  {w.iloc[k]:7.2f}  simple {100 * simple:+8.1f}%  log {log:+.3f}")
