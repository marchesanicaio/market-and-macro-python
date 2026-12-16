# Code from "Wild, managed or planted: how Brazil counts its acai harvest" by Caio Marchesani
# https://caiomarchesani.com/articles/acai-production-brazil/

import pandas as pd
import requests

API = "https://apisidra.ibge.gov.br/values"


def sidra(path):
    """One SIDRA query as a table. The first row of the reply is a header."""
    reply = requests.get(API + path, headers={"Accept": "application/json"}, timeout=120)
    df = pd.DataFrame(reply.json()[1:])
    df["V"] = pd.to_numeric(df["V"], errors="coerce")   # "-" and "..." become empty
    return df


def wide(df):
    """Rows: year and place. Columns: IBGE's variable codes."""
    t = df.pivot_table(index=["D3C", "D1N"], columns="D2C", values="V", aggfunc="sum")
    return t.fillna(0)


# Crop survey (PAM, table 5457): 216 hectares harvested, 214 tonnes, 215 value in R$ thousand
crop = wide(sidra("/t/5457/n1/all/n3/all/v/216,214,215/p/2015-2025/c782/45982"))
# Extraction survey (PEVS, table 289): 144 tonnes, 145 value in R$ thousand
wild = wide(sidra("/t/289/n1/all/n3/all/v/144,145/p/all/c193/3403"))

br = pd.DataFrame({
    "crop_t": crop.xs("Brasil", level="D1N")["214"],
    "wild_t": wild.xs("Brasil", level="D1N")["144"],
    "hectares": crop.xs("Brasil", level="D1N")["216"],
    "crop_value": crop.xs("Brasil", level="D1N")["215"],
    "wild_value": wild.xs("Brasil", level="D1N")["145"],
}).dropna()
br["total_t"] = br.crop_t + br.wild_t
br["crop_share"] = 100 * br.crop_t / br.total_t
br["kg_per_ha"] = 1000 * br.crop_t / br.hectares
br["crop_rs_t"] = 1000 * br.crop_value / br.crop_t
br["wild_rs_t"] = 1000 * br.wild_value / br.wild_t

print("Brazil, acai fruit, tonnes")
print("year   crop table  extraction      total  crop %  hectares  kg/ha  R$/t crop  R$/t wild")
for y, r in br.iterrows():
    print(f"{y} {r.crop_t:12,.0f} {r.wild_t:11,.0f} {r.total_t:10,.0f} {r.crop_share:7.1f}"
          f" {r.hectares:9,.0f} {r.kg_per_ha:6,.0f} {r.crop_rs_t:10,.0f} {r.wild_rs_t:10,.0f}")

a, b = br.loc["2015"], br.loc["2025"]
print("\n2015 to 2025")
for name in ["crop_t", "wild_t", "hectares", "kg_per_ha"]:
    print(f"  {name:10s} {100 * (b[name] / a[name] - 1):+7.1f}%")
print(f"  hectares x{b.hectares / a.hectares:.3f}, kg per hectare x{b.kg_per_ha / a.kg_per_ha:.3f},"
      f" tonnes x{b.crop_t / a.crop_t:.3f}")
print(f"  extraction in 1986: {wild.loc[('1986', 'Brasil'), '144']:,.0f} t")

# States in 2025, both surveys added
st = pd.DataFrame({"crop_t": crop.loc["2025"]["214"], "wild_t": wild.loc["2025"]["144"]}).fillna(0)
st["total_t"] = st.crop_t + st.wild_t
st = st.drop("Brasil").sort_values("total_t", ascending=False)
print("\nStates, 2025")
for name, r in st.head(8).iterrows():
    print(f"  {name:10s} {r.crop_t:10,.0f} {r.wild_t:9,.0f} {r.total_t:10,.0f} {100 * r.total_t / b.total_t:5.1f}%")
for y in ["2015", "2025"]:
    print(f"  Para share of the crop table, {y}: {100 * crop.loc[(y, 'Pará'), '214'] / br.loc[y, 'crop_t']:.1f}%")
print(f"  Amazonas, crop table: {crop.loc[('2015', 'Amazonas'), '214']:,.0f} t in 2015,"
      f" {crop.loc[('2025', 'Amazonas'), '214']:,.0f} t in 2025")
for name in ["Pará", "Amazonas", "Amapá"]:
    r = crop.loc[("2025", name)]
    print(f"  {name:10s} {1000 * r['214'] / r['216']:7,.0f} kg/ha in 2025")

# Planted with Embrapa's two dryland cultivars in 2022 (Embrapa, 21 March 2023)
embrapa_ha = 39_800 + 13_574
print(f"\nEmbrapa cultivars, 2022: {embrapa_ha:,} ha,"
      f" {100 * embrapa_ha / br.loc['2022', 'hectares']:.1f}% of the {br.loc['2022', 'hectares']:,.0f} ha in the crop table")

# Value per tonne against consumer prices (IPCA index, table 1737, yearly average)
ipca = sidra("/t/1737/n1/all/v/2266/p/201501-202512/d/v2266%2013")
ipca = ipca.groupby(ipca.D3C.str[:4]).V.mean()
rise = ipca["2025"] / ipca["2019"]
print(f"\nConsumer prices, 2019 to 2025: {100 * (rise - 1):+.1f}%")
for col in ["crop_rs_t", "wild_rs_t"]:
    up = br.loc["2025", col] / br.loc["2019", col]
    print(f"  {col}: {100 * (up - 1):+.1f}% in reais, {100 * (up / rise - 1):+.1f}% after inflation")
print(f"  farm-gate value, 2025: R$ {(b.crop_value + b.wild_value) / 1e6:.2f} billion")

# One municipality, and the checks on older figures
im = wide(sidra("/t/5457/n6/1503309/v/216,214/p/2015-2025/c782/45982")).droplevel("D1N")
print("\nIgarape-Miri, crop table")
for y, r in im.iterrows():
    print(f"  {y}: {r['214']:,.0f} t on {r['216']:,.0f} ha, {1000 * r['214'] / r['216']:,.0f} kg/ha")
print(f"  2024 against 2023: {100 * (im.loc['2024', '214'] / im.loc['2023', '214'] - 1):+.1f}%")
rest = br.crop_t - im["214"]
for y, before in [("2024", "2023"), ("2025", "2024")]:
    print(f"  {y}: the town {im.loc[y, '214'] - im.loc[before, '214']:+,.0f} t, Brazil {br.loc[y, 'crop_t'] - br.loc[before, 'crop_t']:+,.0f} t;"
          f" Brazil {100 * (br.loc[y, 'crop_t'] / br.loc[before, 'crop_t'] - 1):+.1f}%,"
          f" Brazil without the town {100 * (rest[y] / rest[before] - 1):+.1f}%")
print(f"Para, 2017, both surveys: {crop.loc[('2017', 'Pará'), '214'] + wild.loc[('2017', 'Pará'), '144']:,.0f} t")
print(f"Amazonas, extraction: {wild.loc[('2010', 'Amazonas'), '144']:,.0f} t in 2010,"
      f" {wild.loc[('2011', 'Amazonas'), '144']:,.0f} t in 2011")
