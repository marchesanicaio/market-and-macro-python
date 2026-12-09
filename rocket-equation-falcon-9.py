# Code from "The rocket equation, worked through on a Falcon 9" by Caio Marchesani
# https://caiomarchesani.com/articles/rocket-equation-falcon-9/

from math import cos, exp, log, pi, radians, sqrt

G0 = 9.80665                      # standard gravity, m/s^2

# SpaceX, Falcon 9 page: published totals
LIFTOFF = 549_054                 # kg, without payload
PAYLOAD = {"low Earth orbit": 22_800, "geostationary transfer": 8_300, "Mars": 4_020}

# Spaceflight101 (first-stage propellant from the FAA; the rest are its estimates)
S1_PROP, S1_DRY = 411_000, 22_200
S2_PROP, S2_DRY = 107_500, 4_000
FAIRING = 1_750
ISP_SEA, ISP_VAC, ISP_UPPER = 282, 311, 348     # seconds


def delta_v(isp, m_start, m_end):
    """Tsiolkovsky: velocity gained by burning from m_start down to m_end."""
    return isp * G0 * log(m_start / m_end)


def falcon(payload, isp1=(ISP_SEA + ISP_VAC) / 2, s2_dry=S2_DRY, held_back=0):
    """Delta-v of each stage, m/s. The fairing rides through the first burn only."""
    upper = S2_PROP + s2_dry + payload
    start = S1_PROP + S1_DRY + FAIRING + upper
    dv1 = delta_v(isp1, start, start - (S1_PROP - held_back))
    dv2 = delta_v(ISP_UPPER, upper, s2_dry + payload)
    return dv1, dv2


stack = S1_PROP + S1_DRY + S2_PROP + S2_DRY + FAIRING
print(f"stage figures add up to {stack:,} kg against the published {LIFTOFF:,} kg "
      f"({stack / LIFTOFF - 1:+.1%})")
print(f"propellant {S1_PROP + S2_PROP:,} kg = {(S1_PROP + S2_PROP) / LIFTOFF:.1%} of the published mass; "
      f"payload to low orbit {PAYLOAD['low Earth orbit'] / (LIFTOFF + PAYLOAD['low Earth orbit']):.1%} of what leaves the pad")
print(f"exhaust velocity: {ISP_SEA * G0:,.0f} m/s at sea level, {ISP_VAC * G0:,.0f} in vacuum, "
      f"{ISP_UPPER * G0:,.0f} for the upper stage")
print(f"mass ratio needed for 9,400 m/s at {ISP_UPPER} s: {exp(9400 / (ISP_UPPER * G0)):.1f}; "
      f"rocket per kilogram of payload: {LIFTOFF / PAYLOAD['low Earth orbit']:.1f}")

# One stage: all the propellant, both dry masses, vacuum figure throughout
for p in (0, PAYLOAD["low Earth orbit"]):
    m0 = stack + p
    print(f"single stage, payload {p:6,} kg: {delta_v(ISP_VAC, m0, m0 - S1_PROP - S2_PROP):,.0f} m/s")

# The masses behind the low-orbit case
p = PAYLOAD["low Earth orbit"]
upper = S2_PROP + S2_DRY + p
start = S1_PROP + S1_DRY + FAIRING + upper
print(f"first stage: {start:,} kg down to {start - S1_PROP:,} kg, mass ratio {start / (start - S1_PROP):.1f}; "
      f"second stage: {upper:,} kg down to {S2_DRY + p:,} kg, mass ratio {upper / (S2_DRY + p):.1f}")

dry = S1_DRY + S2_DRY + FAIRING
print(f"on the pad: propellant {(S1_PROP + S2_PROP) / start:.0%}, tanks, engines and fairing {dry / start:.0%}, payload {p / start:.0%}")
dv1, dv2 = falcon(p)
print(f"first stage: {S1_PROP / (S1_PROP + S2_PROP):.0%} of the propellant, {dv1 / (dv1 + dv2):.0%} of the delta-v")
print("mass ratio for one, two and three times the upper stage's exhaust speed: "
      + ", ".join(f"{exp(n):.1f}" for n in (1, 2, 3)))

# Two stages, for the three published payloads
print("\npayload      stage 1 (282 / 296.5 / 311 s)      stage 2    total   above low orbit")
base = None
for name, p in PAYLOAD.items():
    lo, mid, hi = (falcon(p, isp)[0] for isp in (ISP_SEA, (ISP_SEA + ISP_VAC) / 2, ISP_VAC))
    dv2 = falcon(p)[1]
    base = base or mid + dv2
    print(f"{p:6,} kg   {lo:6,.0f} / {mid:6,.0f} / {hi:6,.0f}          {dv2:6,.0f}   {mid + dv2:6,.0f}   {mid + dv2 - base:+6,.0f}   {name}")

# What orbital mechanics asks for, from a 200 km circular orbit
MU, RE = 398_600.4418, 6_378.137            # km^3/s^2, km
r1, r_geo = RE + 200, 42_164.0
v_circ = sqrt(MU / r1)
to_gto = sqrt(MU * (2 / r1 - 2 / (r1 + r_geo))) - v_circ
MU_SUN, R_EARTH, R_MARS = 1.32712440018e11, 149.598e6, 227.939e6
v_inf = sqrt(MU_SUN / R_EARTH) * (sqrt(2 * R_MARS / (R_EARTH + R_MARS)) - 1)
to_mars = sqrt(v_inf ** 2 + 2 * MU / r1) - v_circ
print(f"\ncircular speed at 200 km: {v_circ:.2f} km/s; burn to geostationary transfer {1000 * to_gto:,.0f} m/s; "
      f"minimum-energy burn towards Mars {1000 * to_mars:,.0f} m/s")
print(f"eastward speed of the ground at 28.5 degrees north: {2 * pi * RE / 86164.1 * cos(radians(28.5)) * 1000:.0f} m/s")

# Sensitivity: the empty mass of the upper stage
for dry in (3_500, 4_000, 4_500):
    row = [sum(falcon(p, s2_dry=dry)) for p in PAYLOAD.values()]
    print(f"upper stage empty at {dry:,} kg: " + ", ".join(f"{v:,.0f}" for v in row) + " m/s")

# Suppose the booster keeps propellant back to land
target = sum(falcon(PAYLOAD["low Earth orbit"]))
for kept in (20_000, 30_000, 40_000):
    lo, hi = 0.0, 30_000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sum(falcon(mid, held_back=kept)) > target else (lo, mid)
    print(f"holding back {kept:,} kg in the first stage: {sum(falcon(PAYLOAD['low Earth orbit'], held_back=kept)) - target:+,.0f} m/s, "
          f"or a payload of {lo:,.0f} kg for the same total")
