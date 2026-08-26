"""
Generate indoor temperature data for a building.

The data is produced by a two-capacitance (2R2C) thermal network: one
capacitance for the indoor air, one for the building fabric. The fabric
stores heat and releases it slowly, which is what gives real buildings their
thermal lag.

The models fitted in models.py deliberately use a *simpler* one-capacitance
(1R1C) description. The generator and the estimator are therefore not the
same model. That mismatch is intentional: fitting the exact model that
generated the data would flatter the physics-based approach and tell us
nothing about how it behaves when the model is wrong, which is the only
situation that occurs in practice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOURS_PER_DAY = 24


@dataclass(frozen=True)
class BuildingParams:
    """2R2C parameters for a small office.

    c_air     : indoor air heat capacity          [kWh/K]
    c_fabric  : building fabric heat capacity     [kWh/K]
    r_ext     : air-to-outdoor thermal resistance [K/kW]
    r_fabric  : air-to-fabric thermal resistance  [K/kW]
    solar_gain: fraction of solar irradiance entering as heat [kW per unit]
    """

    c_air: float = 0.65
    c_fabric: float = 9.0
    r_ext: float = 5.2
    r_fabric: float = 1.1
    solar_gain: float = 2.4


def weather(n_hours: int, seed: int = 0, temp_offset: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Outdoor temperature [C] and solar irradiance [0-1] at hourly steps.

    Outdoor temperature is a daily cycle plus a slower multi-day drift plus
    noise. Solar irradiance is a clipped daily sinusoid scaled by a random
    daily cloud factor, so some days are overcast.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_hours)
    hour = t % HOURS_PER_DAY
    day = t // HOURS_PER_DAY

    daily = -5.5 * np.cos(2 * np.pi * (hour - 3) / HOURS_PER_DAY)
    drift = 3.0 * np.sin(2 * np.pi * t / (7 * HOURS_PER_DAY))
    outdoor = 14.0 + temp_offset + daily + drift + rng.normal(0, 0.35, n_hours)

    cloud = rng.uniform(0.25, 1.0, day.max() + 1)[day]
    solar = np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None) * cloud
    return outdoor, solar


def hvac_schedule(n_hours: int) -> np.ndarray:
    """Heating power [kW]: weekday working hours only."""
    t = np.arange(n_hours)
    hour = t % HOURS_PER_DAY
    weekday = (t // HOURS_PER_DAY) % 7 < 5
    on = weekday & (hour >= 7) & (hour < 18)
    return np.where(on, 3.2, 0.0)


def simulate(
    n_days: int = 60,
    params: BuildingParams | None = None,
    seed: int = 0,
    noise_std: float = 0.15,
    temp_offset: float = 0.0,
) -> dict:
    """Run the 2R2C model at hourly resolution.

    Returns a dict of hourly series. ``indoor`` carries sensor noise;
    ``indoor_true`` does not.
    """
    p = params or BuildingParams()
    n = n_days * HOURS_PER_DAY
    outdoor, solar = weather(n, seed, temp_offset)
    heat = hvac_schedule(n)

    air = np.zeros(n)
    fabric = np.zeros(n)
    air[0] = fabric[0] = 19.0
    dt = 1.0  # hour

    for k in range(n - 1):
        q_ext = (outdoor[k] - air[k]) / p.r_ext
        q_fab = (fabric[k] - air[k]) / p.r_fabric
        q_sol = p.solar_gain * solar[k]
        air[k + 1] = air[k] + dt * (q_ext + q_fab + q_sol + heat[k]) / p.c_air
        fabric[k + 1] = fabric[k] + dt * (-q_fab) / p.c_fabric

    rng = np.random.default_rng(seed + 1000)
    return {
        "hour": np.arange(n),
        "indoor_true": air,
        "indoor": air + rng.normal(0, noise_std, n),
        "outdoor": outdoor,
        "solar": solar,
        "heat": heat,
    }
