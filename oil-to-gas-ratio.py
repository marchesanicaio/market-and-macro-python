# Code from "The oil-to-gas ratio: thirty years of WTI against Henry Hub" by Caio Marchesani
# https://caiomarchesani.com/articles/oil-to-gas-ratio/

import numpy as np
import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
LAST = "2026-11-11"   # last day used when I ran this
PARITY = 5.8          # million Btu in a barrel of crude, EIA's long-standing factor


def fred(series):
    s = pd.read_csv(FRED + series, index_col=0, parse_dates=True, na_values=".").squeeze()
    return s.dropna().loc[:LAST]


wti, hh = fred("DCOILWTICO"), fred("DHHNGSP")      # daily, $ a barrel and $ per million Btu
m = pd.DataFrame({"wti": wti.resample("MS").mean(),
                  "brent": fred("DCOILBRENTEU").resample("MS").mean(),
                  "hh": fred("MHHNGSP"),            # Henry Hub monthly average, complete from 1997
                  "eu": fred("PNGASEUUSDM"),        # IMF, global price of natural gas, EU
                  "asia": fred("PNGASJPUSDM")}).loc["1997":]   # IMF, global price of LNG, Asia
m["ratio"] = m["wti"] / m["hh"]
r = m["ratio"].dropna()
PERIODS = (("1997", "2005"), ("2006", "2008"), ("2009", "2019"), ("2020", "2025"), ("2026", "2026"))
print(f"WTI divided by Henry Hub, monthly, {r.index[0]:%b %Y} to {r.index[-1]:%b %Y} (energy parity {PARITY})")
print("Period      months  median    low   high  gas dearer than oil")
for a, b in PERIODS:
    x = r.loc[a:b]
    print(f"{a}-{b}  {len(x):6d}{x.median():8.1f}{x.min():7.1f}{x.max():7.1f}{(x < PARITY).sum():8d} months")
for label, d in (("highest", r.idxmax()), ("lowest", r.idxmin()), ("latest", r.index[-1])):
    print(f"  {label:8s}{d:%b %Y}: WTI {m.at[d, 'wti']:6.2f}, Henry Hub {m.at[d, 'hh']:5.2f}, ratio {r[d]:5.1f}")
d = r.index[-1]
print(f"  Henry Hub in {d:%b %Y} as a barrel of oil: {m.at[d, 'hh'] * PARITY:.2f}, against WTI at {m.at[d, 'wti']:.2f}")

world = pd.DataFrame({"us": r, "europe": m["brent"] / m["eu"], "asia": m["brent"] / m["asia"]})
print("\nThe ratio in three markets, median by period (Europe and Asia: Brent over the local gas price)")
print("Period          US  Europe    Asia   Asia LNG as % of Brent")
for a, b in PERIODS:
    x = world.loc[a:b]
    pct = (m["asia"] / m["brent"]).loc[a:b].median() * 100
    print(f"{a}-{b}{x['us'].median():8.1f}{x['europe'].median():8.1f}{x['asia'].median():8.1f}{pct:12.1f}%")
x = world["asia"].dropna()
print(f"  Asia: {(x < 12).sum()} of {len(x)} months below 12, highest {x.max():.1f} in {x.idxmax():%b %Y},"
      f" latest {x.iloc[-1]:.1f} in {x.index[-1]:%b %Y}")

spread = (m["eu"] - m["hh"]).dropna()
print("\nEurope minus Henry Hub, $ per million Btu, monthly")
for a, b in (("1997", "2008"), ("2009", "2020"), ("2021", "2022"), ("2023", "2025"), ("2026", "2026")):
    x = spread.loc[a:b]
    print(f"  {a}-{b}: median {x.median():6.2f}, widest {x.max():6.2f} in {x.idxmax():%b %Y},"
          f" above $10 in {(x > 10).sum()} of {len(x)} months")

print("\nYearly averages, 2016-2025: Henry Hub, Europe, Europe minus Henry Hub")
y = m.loc["2016":"2025", ["hh", "eu"]].groupby(m.loc["2016":"2025"].index.year).mean()
for k, row in y.iterrows():
    print(f"  {k}  {row['hh']:5.2f}  {row['eu']:6.2f}  {row['eu'] - row['hh']:6.2f}")

print("\n2026, monthly: WTI, Henry Hub, Europe, Asia LNG, Europe minus 115% of Henry Hub")
for k, row in m.loc["2026"].dropna(subset=["hh"]).iterrows():
    eu_ = "   n/a" if pd.isna(row["eu"]) else f"{row['eu']:6.2f}"
    jp_ = "   n/a" if pd.isna(row["asia"]) else f"{row['asia']:6.2f}"
    net = "   n/a" if pd.isna(row["eu"]) else f"{row['eu'] - 1.15 * row['hh']:6.2f}"
    print(f"  {k:%b}  {row['wti']:6.2f}  {row['hh']:5.2f}  {eu_}  {jp_}  {net}")

daily = pd.DataFrame({"wti": wti, "hh": hh}).loc["2008":].dropna()
daily = daily.where(daily > 0)                        # WTI closed below zero on 20 Apr 2020: no log there
gap = daily.index.to_series().diff().dt.days
ch = np.log(daily).diff()[gap <= 5].dropna()          # skip changes across gaps in the data
print(f"\nDaily log changes, {ch.index[0]:%d %b %Y} to {ch.index[-1]:%d %b %Y}")
print("Period     Henry Hub: median  over 5%  volatility    WTI: median  over 5%  volatility  correlation")
for a, b in (("2008", "2014"), ("2015", "2019"), ("2020", "2025"), ("2026", "2026")):
    x = ch.loc[a:b]
    med, big, vol = x.abs().median() * 100, (x.abs() > 0.05).mean() * 100, x.std() * np.sqrt(252) * 100
    print(f"{a}-{b}  {med['hh']:13.1f}%{big['hh']:8.1f}%{vol['hh']:11.1f}%"
          f"{med['wti']:13.1f}%{big['wti']:8.1f}%{vol['wti']:11.1f}%{x['hh'].corr(x['wti']):12.2f}")
for label, d in (("largest rise", ch["hh"].idxmax()), ("largest fall", ch["hh"].idxmin())):
    prev = daily.index[daily.index.get_loc(d) - 1]
    print(f"  Henry Hub {label}: {prev:%d %b %Y} {daily.at[prev, 'hh']:.2f} to {d:%d %b %Y} {daily.at[d, 'hh']:.2f}")

print(f"  Henry Hub highest daily price: {hh.idxmax():%d %b %Y} {hh.max():.2f},"
      f" from {hh.loc[:hh.idxmax()].iloc[-2]:.2f} on {hh.loc[:hh.idxmax()].index[-2]:%d %b %Y}")

yoy = np.log(m[["wti", "hh"]]).diff(12).dropna()
print("\nCorrelation of twelve-month log changes, monthly WTI against Henry Hub")
for a, b in (("1998", "2008"), ("2009", "2019"), ("2020", "2026")):
    x = yoy.loc[a:b]
    print(f"  {a}-{b}: {x['wti'].corr(x['hh']):5.2f} over {len(x)} months")

x = ch.loc["2010":"2025", "hh"].abs()
season = x.groupby(x.index.month).agg(["median", lambda s: (s > 0.05).mean()]) * 100
print("\nHenry Hub by calendar month, 2010-2025: median daily move, share of days over 5%")
for k, (med, big) in season.iterrows():
    print(f"  {pd.Timestamp(2000, k, 1):%b}  {med:4.1f}%  {big:4.0f}%")
