# Code from "The spark spread: from heat rate to a gas plant’s margin" by Caio Marchesani
# https://caiomarchesani.com/articles/spark-spread/

import pandas as pd

ICE = "https://www.eia.gov/electricity/wholesale/xls/"
FILES = [f"archive/ice_electric-{y}final.xlsx" for y in range(2018, 2026)] + ["ice_electric-2026.xlsx"]
GAS = "https://www.eia.gov/dnav/ng/hist/rngwhhdD.htm"
HUB, END = "PJM WH Real Time Peak", "2026-11-11"
BTU_PER_KWH = 3412                          # one kilowatt-hour, as heat
HEAT_RATE = {"combined cycle": 7535, "gas turbine": 10975, "steam turbine": 10293}   # EIA Table 8.2, gas-fired, 2025, Btu per kWh

print(f"{BTU_PER_KWH:,} Btu per kWh. Efficiency: " + ", ".join(f"{k} {BTU_PER_KWH / v:.1%}" for k, v in HEAT_RATE.items()))

# Power: one price for each delivery day, $ per MWh
ice = pd.concat([pd.read_excel(ICE + f) for f in FILES], ignore_index=True)
ice.columns = [" ".join(str(c).split()) for c in ice.columns]
ice = ice[ice["Price hub"] == HUB]
power = pd.DataFrame({"day": pd.to_datetime(ice["Delivery start date"].astype(str), format="mixed", errors="coerce"),
                      "power": pd.to_numeric(ice["Wtd avg price $/MWh"], errors="coerce")}).dropna()
power = power.drop_duplicates("day").sort_values("day")
power = power[power["day"] <= END]

# Gas: EIA lists Henry Hub a week to a row, Monday to Friday, $ per million Btu
week = pd.read_html(GAS, match="Week Of")[0]
week.columns = [str(c).strip() for c in week.columns]
week = week.dropna(subset=["Week Of"])
monday = pd.to_datetime(week["Week Of"].str.extract(r"(\d{4}) (\w{3})-\s*(\d+)").agg(" ".join, axis=1), format="%Y %b %d")
gas = pd.concat([pd.DataFrame({"gas_day": monday + pd.Timedelta(days=i), "gas": pd.to_numeric(week[name], errors="coerce")})
                 for i, name in enumerate(["Mon", "Tue", "Wed", "Thu", "Fri"])]).dropna().sort_values("gas_day")

# Each delivery day is set against the last gas price before it
df = pd.merge_asof(power, gas, left_on="day", right_on="gas_day", allow_exact_matches=False).dropna().set_index("day")
df["heat"] = df["power"] / df["gas"]                                   # implied heat rate, million Btu per MWh
for name, rate in HEAT_RATE.items():
    df[name] = df["power"] - rate / 1000 * df["gas"]                   # spark spread, $ per MWh
print(f"{len(df):,} delivery days from {df.index[0]:%d %b %Y} to {df.index[-1]:%d %b %Y}")

last = df.iloc[-1]
print(f"\n{df.index[-1]:%d %b %Y}: power ${last['power']:.2f}, gas ${last['gas']:.2f} ({last['gas_day']:%d %b}), implied heat rate {last['heat']:.1f}")
for name in ("combined cycle", "gas turbine"):
    print(f"  {name}: fuel ${HEAT_RATE[name] / 1000 * last['gas']:.2f} a MWh, spark spread ${last[name]:.2f}")

print("\nyear   days   power    gas   implied   combined cycle     gas turbine")
print("                $/MWh  $/MMBtu  heat rate  spread  days>0    spread  days>0")
for year, g in list(df.groupby(df.index.year)) + [("all", df)]:
    print(f"{year!s:<5}{len(g):6,}{g['power'].mean():8.1f}{g['gas'].mean():7.2f}{g['heat'].median():10.1f}"
          f"{g['combined cycle'].mean():9.1f}{(g['combined cycle'] > 0).mean():8.1%}"
          f"{g['gas turbine'].mean():10.1f}{(g['gas turbine'] > 0).mean():8.1%}")

print("\nmedian implied heat rate by calendar month: "
      + " ".join(f"{pd.Timestamp(2000, m, 1):%b} {h:.1f}" for m, h in df.groupby(df.index.month)["heat"].median().items()))

print("\nlargest combined-cycle spreads:")
for day, row in df.nlargest(5, "combined cycle").iterrows():
    print(f"  {day:%d %b %Y}  power ${row['power']:,.2f}  gas ${row['gas']:.2f}  spread ${row['combined cycle']:,.2f}")

mw = 500
burn = mw * HEAT_RATE["combined cycle"] / 1000
print(f"\na {mw} MW combined cycle burns {burn:,.0f} million Btu an hour; at each year's average spread it clears, $ an hour: "
      + ", ".join(f"{year} {mw * g['combined cycle'].mean():,.0f}" for year, g in df.groupby(df.index.year)))
