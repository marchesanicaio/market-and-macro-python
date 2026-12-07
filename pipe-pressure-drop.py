# Code from "Pressure drop in a pipeline: Trans-Alaska at a quarter of its flow" by Caio Marchesani
# https://caiomarchesani.com/articles/pipe-pressure-drop-calculation/

from math import log, log10, pi, sqrt

# Units
BBL, LB, INCH, MILE, FOOT = 0.158987294928, 0.45359237, 0.0254, 1609.344, 0.3048   # m3, kg, m, m, m
PSI, HP, G = 6894.757293168, 745.6998716, 9.80665                                  # Pa, W, m/s2

# Alyeska, TAPS Fact Book and throughput pages
OD = 48.0                                    # outside diameter, inches
WALLS = ((0.462, 466), (0.562, 334))         # wall thickness in inches, miles of each
LINEFILL = 9_059_057                         # barrels in the line, as published
RHO = 301.8 * LB / BBL                       # 301.8 lb a barrel, in kg/m3
THROUGHPUT = {2025: 462_821, 2002: 1_000_916, 1988: 2_032_928}   # barrels a day, yearly averages
RECORD_DAY = 2_145_297                       # 14 January 1988
ATIGUN = 4_739                               # feet, crest of Atigun Pass
ATIGUN_MILE = 166.6                          # pipeline milepost of the crest
MAX_PRESSURE = 1_180                         # psi, maximum operating

# Not from Alyeska
NU = 10.2e-6          # m2/s: ExxonMobil assay of Alaska North Slope crude, 10.2 cSt at 20 C
ROUGHNESS = 0.00015 * FOOT   # m: assumed, Moody's 0.00015 ft for commercial steel
MOTOR_HP = 6_500      # each mainline pump motor, as reported by Petroleum News


def colebrook(re, rel_rough):
    """Darcy friction factor for turbulent flow, by repeated substitution."""
    f = 0.02
    for _ in range(50):
        f = (-2 * log10(rel_rough / 3.7 + 2.51 / (re * sqrt(f)))) ** -2
    return f


def section(bpd, wall, od=OD, nu=NU, rough=ROUGHNESS):
    """Flow in one wall thickness: speed, Reynolds number, friction factor, Pa lost per metre."""
    d = (od - 2 * wall) * INCH
    v = bpd * BBL / 86_400 / (pi * d * d / 4)
    re = v * d / nu
    f = colebrook(re, rough / d)
    return d, v, re, f, f * RHO * v * v / (2 * d)


def friction(bpd, **kw):
    """Pressure lost to friction over the whole line, in Pa."""
    return sum(section(bpd, wall, **kw)[4] * miles * MILE for wall, miles in WALLS)


def power(bpd, pascals):
    """Hydraulic power in watts: pressure times volume flow."""
    return bpd * BBL / 86_400 * pascals


# 1. The geometry against Alyeska's own figures
per_mile = [pi * ((OD - 2 * w) * INCH) ** 2 / 4 * MILE / BBL for w, _ in WALLS]
fill = sum(b * miles for b, (_, miles) in zip(per_mile, WALLS))
print(f"barrels a mile: {per_mile[0]:,.0f} and {per_mile[1]:,.0f} (Alyeska: 11,366 and 11,270); "
      f"line fill {fill:,.0f} (Alyeska: {LINEFILL:,})")
print(f"days in the line: {fill / THROUGHPUT[2025]:.1f} at the 2025 rate, {fill / 464_784:.1f} at the 2024 rate "
      f"(Alyeska: 19.5 for 2024), {fill / THROUGHPUT[1988]:.1f} at the 1988 rate")

# 2. One metre of pipe at the 2025 rate
now = THROUGHPUT[2025]
d, v, re, f, grad = section(now, WALLS[0][0])
print(f"\ndensity {RHO:.0f} kg/m3; inside diameter {d / INCH:.3f} in = {d:.4f} m; flow {now * BBL / 86_400:.3f} m3/s")
print(f"speed {v:.3f} m/s = {v / MILE * 3600:.2f} mph; Reynolds number {re:,.0f}; relative roughness {ROUGHNESS / d:.6f}; "
      f"friction factor {f:.4f}")
print(f"dynamic pressure {RHO * v * v / 2:.0f} Pa; loss {grad:.2f} Pa a metre = {grad * MILE / PSI:.2f} psi a mile")

# 3. The whole line, and the climb
dp = friction(now)
climb = RHO * G * ATIGUN * FOOT
print(f"\nfriction over 800 miles: {dp / 1e6:.2f} MPa = {dp / PSI:,.0f} psi = {dp / RHO / G:,.0f} m of oil; "
      f"hydraulic power {power(now, dp) / 1e6:.2f} MW")
print(f"climb to Atigun Pass: {ATIGUN * FOOT:,.0f} m = {climb / 1e6:.2f} MPa = {climb / PSI:,.0f} psi; "
      f"power {power(now, climb) / 1e6:.1f} MW, {climb / dp:.1f} times the friction")
motor = MOTOR_HP * HP / 1e6
print(f"one motor {motor:.2f} MW, twelve {12 * motor:.1f} MW; friction plus climb "
      f"{power(now, dp + climb) / 1e6:.1f} MW = {power(now, dp + climb) / 1e6 / (12 * motor):.0%} of that")

# 4. Bernoulli's terms at the 2025 rate, and the line either side of the crest
thick = section(now, WALLS[1][0])[1]
print(f"\nspeed term {RHO * v * v / 2:.0f} Pa, and {RHO * thick * thick / 2:.0f} Pa where the wall is thicker; "
      f"height term {RHO * G:,.0f} Pa a metre, the friction of {RHO * G / grad / 1000:.1f} km of pipe")
print("friction uses " + ", ".join(f"{section(bpd, WALLS[0][0])[4] / RHO / G * 1000:.2f} m of height a km in {year}"
                                   for year, bpd in THROUGHPUT.items())
      + f"; {MAX_PRESSURE:,} psi holds up {MAX_PRESSURE * PSI / RHO / G:,.0f} m of oil")
north, south = ATIGUN_MILE / 800, 1 - ATIGUN_MILE / 800
for label, bpd in (("2025", now), ("1988", THROUGHPUT[1988])):
    p = friction(bpd) / PSI
    print(f"{label}: Prudhoe Bay to the crest, friction {p * north:,.0f} psi + climb {climb / PSI:,.0f} = {p * north + climb / PSI:,.0f} psi; "
          f"crest to Valdez, friction {p * south:,.0f} psi against {climb / PSI:,.0f} returned")
print(f"2025: surplus south of the crest {climb / PSI - dp / PSI * south:,.0f} psi; power to reach the crest "
      f"{power(now, dp * north + climb) / 1e6:.1f} MW = {power(now, dp * north + climb) / 1e6 / (12 * motor):.0%} of the twelve motors")

# 5. The same pipe at earlier rates
print("\nyear   barrels a day   m/s   Reynolds   factor   kPa/km      psi      MW   days")
for year, bpd in THROUGHPUT.items():
    _, v, re, f, grad = section(bpd, WALLS[0][0])
    p = friction(bpd)
    print(f"{year}   {bpd:13,}  {v:.2f}   {re:8,.0f}   {f:.4f}   {grad:6.1f}   {p / PSI:6,.0f}   {power(bpd, p) / 1e6:5.1f}   {fill / bpd:4.1f}")
peak = THROUGHPUT[1988]
print(f"1988 against 2025: flow x{peak / now:.1f}, pressure x{friction(peak) / dp:.1f}, "
      f"power x{power(peak, friction(peak)) / power(now, dp):.0f}")
limit = 11 * MAX_PRESSURE
print(f"eleven stations at {MAX_PRESSURE:,} psi: {limit:,} psi")
for label, bpd in (("1988 average", peak), ("record day", RECORD_DAY)):
    p = friction(bpd) / PSI
    print(f"{label}: friction {p:,.0f} psi; with the climb and nothing recovered on the descent {p + climb / PSI:,.0f} psi; "
          f"share of the climb to recover to stay within eleven stations {max(0, p + climb / PSI - limit) / (climb / PSI):.0%}")

# 6. Other diameters at the 1988 rate
for od in (36, 42, 48, 54):
    p = friction(peak, od=od)
    print(f"{od}-inch pipe: {section(peak, WALLS[0][0], od=od)[1]:.2f} m/s, {p / PSI:6,.0f} psi, {power(peak, p) / 1e6:5.0f} MW")
bore = lambda od: (od - 2 * WALLS[0][0]) * INCH
print(f"exponent on diameter between 42 and 48 inches: "
      f"{log(friction(peak, od=42) / friction(peak, od=48)) / log(bore(48) / bore(42)):.1f}")

# 7. The two inputs that are not Alyeska's
print("; ".join(f"viscosity {cst} cSt: {friction(now, nu=cst * 1e-6) / PSI:,.0f} psi" for cst in (6.3, 10.2, 20.5)))
print("; ".join(f"roughness {label}: {friction(now, rough=ROUGHNESS * k) / PSI:,.0f} psi"
                for label, k in (("a thirtieth", 1 / 30), ("as assumed", 1), ("three times", 3))))
