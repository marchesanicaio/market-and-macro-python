# Code from "The carry trade since 2000: the yen and the Brazilian real against the dollar" by Caio Marchesani
# https://caiomarchesani.com/articles/carry-trade/

import numpy as np
import pandas as pd

START, END = "2000-01", "2026-10"
FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="
SGS = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.4390/dados?formato=json&dataInicial=01/01/2000&dataFinal=31/10/2026"


def fred(series):
    """One FRED series as a pandas Series, missing days dropped."""
    return pd.read_csv(FRED + series, index_col=0, parse_dates=True, na_values=".")[series].dropna()


def month_end(daily):
    """Last published value of each month."""
    return daily.groupby(daily.index.to_period("M")).last()


def monthly(series):
    s = fred(series)
    s.index = s.index.to_period("M")
    return s


# Exchange rates (Federal Reserve H.10, noon rates in New York) and the VIX, at month-end
yen_daily = fred("DEXJPUS")                      # yen per dollar
yen, real, vix = month_end(yen_daily), month_end(fred("DEXBZUS")), month_end(fred("VIXCLS"))

# Overnight rates: federal funds and the Japanese call rate in % a year, the Selic in % a month
fed, call = monthly("FEDFUNDS"), monthly("IRSTCI01JPM156N")
selic = pd.read_json(SGS)                        # Banco Central do Brasil, series 4390
selic.index = pd.to_datetime(selic["data"], format="%d/%m/%Y").dt.to_period("M")
selic = selic["valor"].astype(float)

m = pd.DataFrame(index=pd.period_range(START, END, freq="M"))
usd, jpy, brl = np.log1p(fed / 1200), np.log1p(call / 1200), np.log1p(selic / 100)   # a month of interest, in logs
m["yen_gap"], m["yen_fx"] = usd - jpy, np.log(yen).diff()        # borrow yen, hold dollars
m["real_gap"], m["real_fx"] = brl - usd, -np.log(real).diff()    # borrow dollars, hold reais
m = m.loc[START:END]
for t in ("yen", "real"):
    m[t] = m[t + "_gap"] + m[t + "_fx"]
m["vix_change"] = vix.diff()
assert not m.isna().any().any()

pct = lambda logs: (np.exp(logs) - 1) * 100
mon = lambda p: p.strftime("%b %Y")
print(f"{len(m)} months, {mon(m.index[0])} to {mon(m.index[-1])}")
print(f"yen per dollar {yen['1999-12']:.2f} to {yen[END]:.2f}; reais per dollar {real['1999-12']:.4f} to {real[END]:.4f}")
print(f"one unit left in cash for the whole period: dollar {np.exp(usd[START:END].sum()):.2f}, yen {np.exp(jpy[START:END].sum()):.3f}, real {np.exp(brl[START:END].sum()):.2f}")
selic_year = ((1 + selic[END] / 100) ** 12 - 1) * 100
print(f"rates in {mon(m.index[-1])}: federal funds {fed[END]:.2f}%, call rate {call[END]:.2f}%, Selic {selic[END]:.2f}% a month ({selic_year:.1f}% a year); "
      f"gaps {fed[END] - call[END]:.2f} and {selic_year - fed[END]:.1f} points")

# 1. The fall of July and August 2024, in daily data
hi, lo = yen_daily["2024-07-10"], yen_daily["2024-08-05"]
gap = fed["2024-07"] - call["2024-07"]
print(f"\n10 Jul 2024 {hi:.2f}, 5 Aug 2024 {lo:.2f}: {(lo / hi - 1) * 100:.2f}% in {len(yen_daily['2024-07-10':'2024-08-05']) - 1} trading days")
print(f"rate gap in July 2024: {gap:.2f} points a year, so the fall was {-(lo / hi - 1) * 100 / gap:.1f} years of it")

# 2. Calendar 2024 in money
y = slice("2024-01", "2024-12")
d0, d1, r0, r1 = yen["2023-12"], yen["2024-12"], real["2023-12"], real["2024-12"]
grow = lambda rate, per: float(np.prod(1 + rate[y] / per))
first, last = yen_daily["2023-12"].index[-1], yen_daily["2024-12"].index[-1]
print(f"\n2024 runs from {first:%d %b %Y} to {last:%d %b %Y}; the call rate that year was at most {call[y].max():.2f}%")
dollars, owed_yen = 100e6 / d0 * grow(fed, 1200), 100e6 * grow(call, 1200)
print(f"2024, yen trade: 100,000,000 yen at {d0:.2f} is ${100e6 / d0:,.0f}; with interest ${dollars:,.0f};\n"
      f"  at {d1:.2f} that is {dollars * d1:,.0f} yen; owed {owed_yen:,.0f}; result {dollars * d1 - owed_yen:+,.0f} yen")
reais, owed_usd = 1e6 * r0 * grow(selic, 100), 1e6 * grow(fed, 1200)
print(f"2024, real trade: $1,000,000 at {r0:.4f} is {1e6 * r0:,.0f} reais; with interest {reais:,.0f};\n"
      f"  at {r1:.4f} that is ${reais / r1:,.0f}; owed ${owed_usd:,.0f}; result -${owed_usd - reais / r1:,.0f}")
for t in ("yen", "real"):
    s = m.loc[y]
    print(f"  {t}: gap {pct(s[t + '_gap'].sum()):+.1f}%, currency {pct(s[t + '_fx'].sum()):+.1f}%, together {pct(s[t].sum()):+.1f}%")

# 3. The whole period
print(f"\n{'':34}{'yen trade':>16}{'real trade':>20}")


def row(label, f):
    print(f"{label:34}{f('yen'):>16}{f('real'):>20}")


def drawdown(t):
    cum = m[t].cumsum()
    under = cum - cum.cummax().clip(lower=0)
    trough = under.idxmin()
    peak = cum[:trough].idxmax()
    back = cum[trough:][cum[trough:] >= cum[peak]]
    end = f"back {mon(back.index[0])}" if len(back) else f"not back, {pct(under.iloc[-1]):.1f}% in {mon(m.index[-1])}"
    return f"{pct(under.min()):.1f}% ({mon(peak)} to {mon(trough)}, {end})"


def year_gap(t):
    year = m[t + "_gap"].rolling(12).sum().dropna()
    return f"{int((-m[t][year.index] > year).sum())} of {len(year)}"


years = m.groupby(m.index.year)[["yen", "real"]].sum()
row("total", lambda t: f"{pct(m[t].sum()):+,.1f}%")
row("  interest gap alone", lambda t: f"{pct(m[t + '_gap'].sum()):+,.1f}%")
row("  currency alone", lambda t: f"{pct(m[t + '_fx'].sum()):+,.1f}%")
row("average gap, % a year", lambda t: f"{m[t + '_gap'].mean() * 1200:.2f}")
row("average return, % a year (log)", lambda t: f"{m[t].mean() * 1200:.2f}")
row("volatility, % a year", lambda t: f"{m[t].std() * 12 ** 0.5 * 100:.2f}")
row("return over volatility", lambda t: f"{m[t].mean() * 12 / (m[t].std() * 12 ** 0.5):.2f}")
row("losing months", lambda t: f"{(m[t] < 0).sum()} ({(m[t] < 0).mean() * 100:.1f}%)")
row("losing calendar years", lambda t: f"{(years[t] < 0).sum()} of {len(years)}")
row("worst month", lambda t: f"{mon(m[t].idxmin())} {pct(m[t].min()):.2f}%")
row("best month", lambda t: f"{mon(m[t].idxmax())} {pct(m[t].max()):+.2f}%")
row("skewness of monthly returns", lambda t: f"{m[t].skew():.2f}")
row("month lost more than a year's gap", year_gap)
print("deepest fall from a high")
for t in ("yen", "real"):
    print(f"  {t}: {drawdown(t)}")
print("five worst months, real trade: " + ", ".join(f"{mon(p)} {pct(v):.1f}%" for p, v in m["real"].nsmallest(5).items()))
print(f"September 2002: reais per dollar {real['2002-08']:.4f} to {real['2002-09']:.4f}")

# 4. Two halves, split at the real trade's high
for a, b in (("2000-01", "2011-07"), ("2011-08", "2026-10")):
    s = m.loc[a:b]
    print(f"{mon(s.index[0])} to {mon(s.index[-1])}: yen {pct(s['yen'].sum()):+.1f}%, real {pct(s['real'].sum()):+.1f}% "
          f"(real gap {pct(s['real_gap'].sum()):+.1f}%, real currency {pct(s['real_fx'].sum()):+.1f}%)")
print(f"correlation of the two trades' monthly returns: {m['yen'].corr(m['real']):.2f}")
for t in ("yen", "real"):
    cum = m[t].cumsum()
    print(f"{t} trade's lowest point against its start: {pct(cum.min()):.1f}% in {mon(cum.idxmin())}")
flat = m["yen_gap"] * 1200 < 0.25
s = m.loc["2012-01":"2014-12"]
print(f"yen gap under 0.25 points a year in {flat.sum()} months; 2012 to 2014: gap {pct(s['yen_gap'].sum()):+.1f}%, trade {pct(s['yen'].sum()):+.1f}%, "
      f"dollar from {yen['2011-12']:.2f} to {yen['2014-12']:.2f} yen")
print(f"yen trade in July 2024 {pct(m.loc['2024-07', 'yen']):.2f}%, in August 2024 {pct(m.loc['2024-08', 'yen']):.2f}%")

# 5. Months when the VIX jumped
jumps = m["vix_change"].nlargest(20).index
for t in ("yen", "real"):
    print(f"{t}: correlation with the VIX's monthly change {m[t].corr(m['vix_change']):.2f}; in the 20 largest rises "
          f"{pct(m.loc[jumps, t]).mean():.2f}% a month ({(m.loc[jumps, t] < 0).sum()} losses), other months {pct(m[t].drop(jumps)).mean():+.2f}%")

# 6. Interest parity: the high-rate currency's fall regressed on the gap (slope 1 under parity)
for t in ("yen", "real"):
    x, fall = m[t + "_gap"], -m[t + "_fx"]
    slope = np.cov(x, fall)[0, 1] / x.var()
    resid = fall - fall.mean() - slope * (x - x.mean())
    se = (resid.var(ddof=2) / ((x - x.mean()) ** 2).sum()) ** 0.5
    print(f"{t}: slope {slope:.2f} (standard error {se:.2f}); summed currency move as a share of the summed gap {m[t + '_fx'].sum() / m[t + '_gap'].sum() * 100:+.0f}%")

print("\nyear    yen trade  real trade")
for yr, v in years.iterrows():
    print(f"{yr}{pct(v['yen']):>12.1f}{pct(v['real']):>12.1f}")
