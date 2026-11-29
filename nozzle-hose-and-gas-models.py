# Code from "From rocket science to markets" by Caio Marchesani
# https://caiomarchesani.com/articles/from-rocket-science-to-markets/

# Air leaving a tank through a smooth 1 cm2 nozzle: the hose model against the gas model.
from math import sqrt

GAMMA = 1.4          # ratio of specific heats for air
R = 287.0            # gas constant for air, J/(kg K)
P0 = 10e5            # tank pressure, Pa (10 bar)
T0 = 293.15          # tank temperature, K (20 C)
AREA = 1e-4          # nozzle exit area, m2 (1 cm2)

rho0 = P0 / (R * T0)                                   # density in the tank
critical = (2 / (GAMMA + 1)) ** (GAMMA / (GAMMA - 1))  # pressure ratio at which the flow chokes


def hose_model(p_out):
    """Bernoulli with constant density, the garden-hose assumption."""
    return AREA * sqrt(2 * rho0 * (P0 - p_out))


def gas_model(p_out):
    """Isentropic flow of a perfect gas; the exit cannot fall below the critical ratio."""
    r = max(p_out / P0, critical)
    term = r ** (2 / GAMMA) - r ** ((GAMMA + 1) / GAMMA)
    return AREA * P0 * sqrt(2 * GAMMA / ((GAMMA - 1) * R * T0) * term)


print(f"tank density {rho0:.2f} kg/m3, critical pressure ratio {critical:.3f}")
print("outside bar   hose g/s   gas g/s   hose model over by")
for bar in (9.5, 9.0, 8.0, 6.0, 5.28, 3.0, 1.0):
    p_out = bar * 1e5
    hose, gas = 1000 * hose_model(p_out), 1000 * gas_model(p_out)
    print(f"{bar:11.2f} {hose:10.1f} {gas:9.1f} {100 * (hose / gas - 1):17.1f}%")
