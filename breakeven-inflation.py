# Code from "Breakeven inflation as a forecast: 23 years against the CPI" by Caio Marchesani
# https://caiomarchesani.com/articles/breakeven-inflation/

import numpy as np
import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
LAST = "2026-11-06"   # last day used when I ran this


def fred(series):
    s = pd.read_csv(FRED + series, index_col=0, parse_dates=True, na_values=".").squeeze()
    return s.dropna().loc[:LAST]


be5, fwd = fred("T5YIE"), fred("T5YIFR")          # 5-year breakeven, 5-year 5-year forward
nominal, real = fred("DGS5"), fred("DFII5")        # 5-year Treasury and 5-year TIPS yields
cpi = fred("CPIAUCNS").asfreq("MS")                # CPI-U, not seasonally adjusted; keeps the Oct 2025 gap
brent = fred("DCOILBRENTEU")
clv = fred("EXPINF5YR")                            # Cleveland Fed model, risk premia taken out

print(f"5-year breakeven, {be5.index[0]:%d %b %Y} to {be5.index[-1]:%d %b %Y}:"
      f" low {be5.min():.2f}% on {be5.idxmin():%d %b %Y}, high {be5.max():.2f}% on {be5.idxmax():%d %b %Y},"
      f" last {be5.iloc[-1]:.2f}%")

# The forecast test: each month's figure against the inflation of the next five years
m = pd.DataFrame({"be": be5.resample("MS").mean(), "nom": nominal.resample("MS").mean(),
                  "real": real.resample("MS").mean()})
m["cleveland"] = clv.reindex(m.index)
m["last12"] = ((cpi / cpi.shift(12) - 1) * 100).reindex(m.index)
m["flat"] = 2.0
m["realised"] = ((cpi.shift(-60) / cpi) ** 0.2 - 1).reindex(m.index) * 100
t = m.dropna(subset=["be", "realised"])
print(f"\n{len(t)} start months with five years of CPI after them, {t.index[0]:%b %Y} to {t.index[-1]:%b %Y}")
periods = (("2003", "2007"), ("2008", "2012"), ("2013", "2019"), ("2020", "2021"), ("2003", "2021"))
print("Start months   n  breakeven  realised   miss")
for a, b in periods:
    x = t.loc[a:b]
    print(f"{a}-{b}  {len(x):5d}{x['be'].mean():10.2f}{x['realised'].mean():10.2f}{(x['realised'] - x['be']).mean():+7.2f}")
print("\nRoot mean square error in points a year, and share of months within 0.5 point")
print("Start months   breakeven     Cleveland Fed  last 12 months  flat 2%")
for a, b in periods:
    x = t.loc[a:b]
    cells = []
    for col in ("be", "cleveland", "last12", "flat"):
        e = x["realised"] - x[col]
        cells.append(f"{np.sqrt((e ** 2).mean()):5.2f} ({(e.abs() <= 0.5).mean() * 100:3.0f}%)")
    print(f"{a}-{b}    " + "   ".join(cells))

miss = t["realised"] - t["be"]
print("\nLargest misses, November 2008 and January 2021")
for d in (miss.idxmax(), miss.idxmin(), pd.Timestamp("2008-11-01"), pd.Timestamp("2021-01-01")):
    r = t.loc[d]
    print(f"  {d:%b %Y}: 5-year yield {r['nom']:.2f}%, TIPS {r['real']:.2f}%, breakeven {r['be']:.2f}%,"
          f" Cleveland Fed {r['cleveland']:.2f}%, inflation over the next five years {r['realised']:.2f}% a year")

d = miss.idxmax()
r = t.loc[d]
plain = 100_000 * (1 + r["nom"] / 100) ** 5
tips = 100_000 * ((1 + r["real"] / 100) * (1 + r["realised"] / 100)) ** 5
print(f"  $100,000 for five years from {d:%b %Y}: nominal {plain:,.0f}, inflation-linked {tips:,.0f}")

print("\n2026, monthly: CPI over twelve months, 5-year breakeven, 5-year 5-year forward, Cleveland Fed 5-year, Brent")
mon = pd.DataFrame({"cpi": (cpi / cpi.shift(12) - 1) * 100, "be": be5.resample("MS").mean(),
                    "fwd": fwd.resample("MS").mean(), "clv": clv, "brent": brent.resample("MS").mean()}).loc["2026"]
for k, r in mon.iterrows():
    c, e = ("  n/a" if pd.isna(r[x]) else f"{r[x]:5.2f}" for x in ("cpi", "clv"))
    print(f"  {k:%b}  {c}  {r['be']:5.2f}  {r['fwd']:5.2f}  {e}  {r['brent']:7.2f}")

daily = pd.DataFrame({"be": be5, "fwd": fwd, "brent": brent}).dropna()
print("\nDaily change in basis points for a 1% move in Brent (slope, correlation)")
for a, b in (("2016", "2025"), ("2026", "2026")):
    x = daily.loc[a:b]
    oil = np.log(x["brent"]).diff() * 100
    for col, name in (("be", "5-year breakeven"), ("fwd", "5y5y forward")):
        ch = x[col].diff() * 100
        ok = oil.notna() & ch.notna()
        slope = np.polyfit(oil[ok], ch[ok], 1)[0]
        print(f"  {a}-{b}  {name:17s}{slope:6.2f}  {oil[ok].corr(ch[ok]):5.2f}")
