"""Synthetic equipment lifespan data generation.

All data in this project is synthetic. It is generated from a hand-written
formula with a fixed seed so results are reproducible. It does not describe
any real equipment, site, or employer dataset.
"""

from __future__ import annotations

import numpy as np

FEATURE_NAMES = [
    "operating_hours_per_day",
    "avg_temperature_c",
    "vibration_mm_s",
    "load_factor",
    "maintenance_interval_days",
    "humidity_pct",
    "dust_exposure_index",
    "power_cycles_per_day",
]

TARGET_NAME = "lifespan_months"


def generate_dataset(n_samples: int = 4000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Return (X, y): synthetic sensor/usage features and lifespan in months.

    The lifespan formula is deliberately non-linear: heat and vibration hurt
    disproportionately at high values, there is a heat-regime penalty above
    75 C, maintenance helps in policy tiers (90 and 180 days), and load
    interacts with temperature while humidity interacts with dust. That
    structure is what makes a linear model and a tree ensemble worth
    comparing.
    """
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10")
    rng = np.random.default_rng(seed)

    hours = rng.uniform(4.0, 24.0, n_samples)
    temperature = np.clip(rng.normal(55.0, 16.0, n_samples), 15.0, 98.0)
    vibration = np.clip(rng.lognormal(mean=0.7, sigma=0.55, size=n_samples), 0.3, 9.0)
    load = rng.uniform(0.3, 1.0, n_samples)
    maintenance = rng.uniform(30.0, 365.0, n_samples)
    humidity = rng.uniform(20.0, 95.0, n_samples)
    dust = rng.uniform(0.0, 10.0, n_samples)
    cycles = rng.uniform(1.0, 40.0, n_samples)

    X = np.column_stack(
        [hours, temperature, vibration, load, maintenance, humidity, dust, cycles]
    )

    maintenance_bonus = np.where(
        maintenance <= 90.0, 18.0, np.where(maintenance <= 180.0, 8.0, 0.0)
    )
    heat_regime_penalty = np.where(temperature > 75.0, -14.0, 0.0)
    lifespan = (
        172.0
        - 0.09 * hours**2
        - 0.02 * np.maximum(temperature - 40.0, 0.0) ** 2
        - 2.2 * vibration**1.7
        - 55.0 * load**3
        - 0.5 * load * np.maximum(temperature - 55.0, 0.0)
        + maintenance_bonus
        + heat_regime_penalty
        - 0.035 * humidity * dust
        - 0.018 * cycles**2
        - 0.12 * vibration * hours
        + rng.normal(0.0, 4.0, n_samples)
    )
    y = np.clip(lifespan, 6.0, None)
    return X, y


def train_test_split(
    X: np.ndarray, y: np.ndarray, test_fraction: float = 0.2, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic shuffled split."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    n_test = int(round(len(y) * test_fraction))
    test_idx, train_idx = order[:n_test], order[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]
