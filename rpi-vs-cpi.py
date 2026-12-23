# Code from "RPI vs CPI: a 0.8-point gap since 1989, and why it moves with Bank Rate" by Caio Marchesani
# https://caiomarchesani.com/articles/rpi-vs-cpi/

"""RPI against CPI, January 1989 to November 2026, and how much of the gap follows Bank Rate.
Needs pandas, numpy, requests and lxml."""
import io
import numpy as np
import pandas as pd
import requests

AGENT = {"User-Agent": "Mozilla/5.0"}
END = "2026-11"


def ons(code):
    """One monthly series from the ONS consumer price inflation dataset (MM23)."""
    url = f"https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/{code}/mm23/data"
    months = requests.get(url, headers=AGENT, timeout=60).json()["months"]
    s = pd.Series({pd.Period(pd.to_datetime(m["date"], format="%Y %b"), "M"): float(m["value"]) for m in months})
    return s["1989-01":END]


def bank_rate():
    """Bank Rate as a monthly average, from the Bank of England's table of changes."""
    html = requests.get("https://www.bankofengland.co.uk/boeapps/database/Bank-Rate.asp", headers=AGENT, timeout=60).text
    t = pd.read_html(io.StringIO(html))[0]
    s = pd.Series(t.iloc[:, 1].astype(float).to_numpy(), index=pd.to_datetime(t.iloc[:, 0], format="%d %b %y")).sort_index()
    days = pd.date_range(s.index[0], pd.Period(END, "M").end_time.normalize(), freq="D")
    return s.reindex(days).ffill().groupby(days.to_period("M")).mean()


rpi, cpi, cpih = ons("czbh"), ons("d7g7"), ons("l55o")          # 12-month rates, %
rpi_index, cpi_index = ons("chaw"), ons("d7bt")
gap = rpi - cpi

# 1. The gap, month by month
print(f"{END}: RPI {rpi[END]:.1f}%, CPI {cpi[END]:.1f}%, CPIH {cpih[END]:.1f}%, gap {gap[END]:+.1f}")
print(f"{len(gap)} months from 1989-01: mean gap {gap.mean():+.2f}, median {gap.median():+.1f}; "
      f"RPI above CPI in {(gap > 0.05).sum()}, below in {(gap < -0.05).sum()}, level in {(gap.abs() < 0.05).sum()}")
for when in (gap.idxmax(), gap.idxmin()):
    print(f"  {when}: RPI {rpi[when]:+.1f}%, CPI {cpi[when]:+.1f}%, gap {gap[when]:+.1f}")
print("\n  period             months   mean gap   lowest   highest   RPI above   RPI minus CPIH")
for a, b in (("1989-01", "1996-12"), ("1997-01", "2009-12"), ("2010-01", "2019-12"), ("2020-01", END)):
    g = gap[a:b]
    print(f"  {a} to {b}{len(g):7d}{g.mean():+11.2f}{g.min():+9.1f}{g.max():+10.1f}{(g > 0.05).sum():12d}{(rpi - cpih)[a:b].mean():+17.2f}")

# 2. What the gap compounds to
print("\n  £100 from      by RPI    by CPI   RPI a year   CPI a year   difference")
for start in ("1989-01", "2000-01", "2010-01"):
    years = (pd.Period(END, "M") - pd.Period(start, "M")).n / 12
    r, c = rpi_index[END] / rpi_index[start], cpi_index[END] / cpi_index[start]
    print(f"  {start}{100 * r:12.1f}{100 * c:10.1f}{r ** (1 / years) - 1:12.2%}{c ** (1 / years) - 1:13.2%}{r ** (1 / years) - c ** (1 / years):12.2%}")

# 3. Two formulas on the same two prices
up = np.array([12 / 10, 9 / 10])                    # year one: one shop +20%, the other -10%
back = 1 / up                                       # year two: both return to £10
carli = lambda x: x.mean()                          # arithmetic mean of the price ratios
jevons = lambda x: np.exp(np.log(x).mean())         # geometric mean
print(f"\nCarli:  {carli(up):.4f} then {carli(back):.4f}, chained {carli(up) * carli(back):.4f}")
print(f"Jevons: {jevons(up):.4f} then {jevons(back):.4f}, chained {jevons(up) * jevons(back):.4f}")

# 4. The gap against the change in Bank Rate over the same twelve months
bank = bank_rate()
move = (bank - bank.shift(12)).reindex(gap.index).dropna()
g = gap[move.index]
slope, level = np.polyfit(move, g, 1)
print(f"\ngap = {level:.2f} + {slope:.2f} x (change in Bank Rate over 12 months); correlation {np.corrcoef(move, g)[0, 1]:.2f}, {len(g)} months")
for a, b in (("1990-01", "2009-12"), ("2010-01", END)):
    s, l = np.polyfit(move[a:b], g[a:b], 1)
    print(f"  {a} to {b}: gap = {l:.2f} + {s:.2f} x change; correlation {np.corrcoef(move[a:b], g[a:b])[0, 1]:.2f}")
for when in ("2009-04", "2023-02", END):
    print(f"  {when}: Bank Rate {bank[when]:.2f}% against {bank[pd.Period(when, 'M') - 12]:.2f}% a year before, change {move[when]:+.2f}; "
          f"the line gives {level + slope * move[when]:+.1f}, the gap was {g[when]:+.1f}")

# 5. £1,000 raised every year by the July figure, ten Julys from 2016 to 2025
by_rpi = by_cpi = 1000.0
for year in range(2016, 2026):
    by_rpi *= 1 + rpi[f"{year}-07"] / 100
    by_cpi *= 1 + cpi[f"{year}-07"] / 100
print(f"\n£1,000 after ten July upratings: £{by_rpi:,.0f} by RPI, £{by_cpi:,.0f} by CPI, £{by_rpi - by_cpi:,.0f} apart")
print(f"July 2026: RPI {rpi['2026-07']:.1f}%, CPI {cpi['2026-07']:.1f}%; March 2026 RPI {rpi['2026-03']:.1f}%; September 2026 CPI {cpi['2026-09']:.1f}%")
