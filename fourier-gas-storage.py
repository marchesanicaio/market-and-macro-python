# Code from "Fourier analysis of a time series: US gas storage in two waves" by Caio Marchesani
# https://caiomarchesani.com/articles/fourier-transform-time-series-example/

import numpy as np
import pandas as pd

URL = "https://www.eia.gov/dnav/ng/hist/nw2_epg0_swo_r48_bcfw.htm"
END, YEARS = "2026-11-13", 16
WEEKS = round(YEARS * 365.25 / 7)                       # 835 weeks is 16 years to within a day

# EIA prints a month to a row: up to five week-ending dates, each followed by its value
t = pd.read_html(URL, match="Year-Month")[0].iloc[:, :11]
t.columns = ["month"] + [f"{name}{i}" for i in range(1, 6) for name in ("end", "bcf")]
t = t.dropna(subset=["month"])
year = t["month"].astype(str).str.extract(r"(\d{4})")[0]
storage = pd.concat([pd.Series(pd.to_numeric(t[f"bcf{i}"], errors="coerce").to_numpy(),
                               index=pd.to_datetime(year + "/" + t[f"end{i}"].astype(str).str.strip(),
                                                    format="%Y/%m/%d", errors="coerce")) for i in range(1, 6)])
storage = storage[storage.index.notna()].dropna().sort_index().loc[:END]
print(f"{len(storage)} weeks from {storage.index[0]:%d %b %Y} to {storage.index[-1]:%d %b %Y}, "
      f"lowest {storage.min():,.0f} Bcf on {storage.idxmin():%d %b %Y}, highest {storage.max():,.0f} on {storage.idxmax():%d %b %Y}")

# 1. Four points, by hand: the levels 13 weeks apart through the last year of the sample
q = storage.iloc[[-52, -39, -26, -13]]
a, b, c, d = q.to_numpy()
print("\nfour points: " + ", ".join(f"{day:%d %b %Y} {v:,.0f}" for day, v in q.items()))
print(f"mean {(a + b + c + d) / 4:,.1f}; yearly term {a - c:+,.0f} and {b - d:+,.0f}, amplitude {np.hypot(a - c, b - d) / 2:,.1f}; "
      f"half-yearly term {(a - b + c - d) / 4:+,.1f}")
print("numpy's fft on the same four: " + ", ".join(f"{z.real:,.0f}{z.imag:+,.0f}i" for z in np.fft.fft(q.to_numpy())))

# 2. Sixteen whole years
x = storage.iloc[-WEEKS:]
n = np.arange(WEEKS)
slope, level = np.polyfit(n, x.to_numpy(), 1)
resid = x.to_numpy() - (level + slope * n)
X = np.fft.rfft(resid)
power = np.abs(X) ** 2
share = power / power[1:].sum()
print(f"\n{WEEKS} weeks from {x.index[0]:%d %b %Y}; trend {slope * 365.25 / 7:+.1f} Bcf a year; "
      f"standard deviation about the trend {resid.std():,.0f} Bcf")
print("  cycles in the sample   period, weeks   amplitude, Bcf   share of variance")
for k in sorted(np.argsort(power[1:])[::-1][:5] + 1):
    print(f"  {k:10d}{WEEKS / k:21.1f}{2 * abs(X[k]) / WEEKS:17.0f}{share[k]:19.1%}")


def cycle(k):
    """The sine wave at k cycles in the sample, as a weekly series."""
    return 2 / WEEKS * (X[k] * np.exp(2j * np.pi * k * n / WEEKS)).real


# 3. How much two waves rebuild
year_wave, half_wave = cycle(YEARS), cycle(2 * YEARS)
fit = level + slope * n + year_wave + half_wave
left = x.to_numpy() - fit
print(f"\nyearly wave alone {share[YEARS]:.1%} of the variance; with the half-yearly wave {share[YEARS] + share[2 * YEARS]:.1%}; "
      f"what is left has a standard deviation of {left.std():,.0f} Bcf")
ranked = np.sort(share[1:])[::-1].cumsum()
print(f"waves needed, largest first, out of {len(share) - 1}: " + ", ".join(f"{np.searchsorted(ranked, p) + 1} for {p:.0%}" for p in (0.9, 0.95, 0.99)))
alone = pd.Series(year_wave[-53:], index=x.index[-53:])
print(f"the yearly wave alone crests on {alone.idxmax():%d %b} and bottoms on {alone.idxmin():%d %b}")
season = pd.Series((year_wave + half_wave)[-53:], index=x.index[-53:])
print(f"the two waves over the last year: top {season.max():+,.0f} Bcf on {season.idxmax():%d %b}, bottom {season.min():+,.0f} on {season.idxmin():%d %b}; "
      f"{(season.idxmax() - season.idxmin()).days // 7} weeks up and {52 - (season.idxmax() - season.idxmin()).days // 7} down")
print(f"last week, {x.index[-1]:%d %b %Y}: reported {x.iloc[-1]:,.0f} Bcf, fitted {fit[-1]:,.0f}")
worst = pd.Series(left, index=x.index)
far = worst.loc[worst.abs().groupby(worst.index.year).idxmax()]          # the widest miss of each calendar year
print("furthest from the fit: " + "; ".join(f"{day:%d %b %Y} {v:+,.0f} Bcf" for day, v in far.loc[far.abs().nlargest(3).index].items()))

# 4. The same sum on a sample half a year longer: sixteen and a half years
full = storage.iloc[-(WEEKS + 26):].to_numpy()
m = np.arange(len(full))
r2 = full - np.polyval(np.polyfit(m, full, 1), m)
P2 = np.abs(np.fft.rfft(r2)) ** 2
s2 = P2 / P2[1:].sum()
top = int(np.argmax(P2[1:]) + 1)
print(f"\n{len(full)} weeks ({len(full) * 7 / 365.25:.2f} years): largest bin {top}, period {len(full) / top:.1f} weeks, share {s2[top]:.1%}; "
      f"bin {top - 1}, period {len(full) / (top - 1):.1f} weeks, share {s2[top - 1]:.1%}")
