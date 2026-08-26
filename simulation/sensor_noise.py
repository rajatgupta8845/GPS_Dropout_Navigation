"""
Reusable noise/bias/drift generators used by both the ground and drone
simulators. Keeping this in one place means every sensor in the project is
corrupted the same way, and the amount of corruption is fully configurable.
"""

import numpy as np


def gaussian_noise(rng: np.random.Generator, shape, std) -> np.ndarray:
    """White sensor noise. std may be a scalar or an array broadcastable to shape."""
    std_arr = np.asarray(std, dtype=float)
    if np.all(std_arr <= 0):
        return np.zeros(shape)
    return rng.normal(0.0, 1.0, size=shape) * std_arr


def random_walk_bias(rng: np.random.Generator, n_steps: int, walk_std: float, start: float = 0.0) -> np.ndarray:
    """Slowly wandering sensor bias (e.g. IMU bias, barometer drift)."""
    steps = rng.normal(0.0, walk_std, size=n_steps)
    bias = start + np.cumsum(steps)
    return bias


def sampling_jitter(rng: np.random.Generator, n_steps: int, dt: float, jitter_std: float) -> np.ndarray:
    """Timestamps that are not perfectly evenly spaced, like a real sensor bus."""
    jitter = rng.normal(0.0, jitter_std, size=n_steps)
    dt_array = np.clip(dt + jitter, dt * 0.2, dt * 3.0)
    timestamps = np.cumsum(dt_array) - dt_array[0]
    return timestamps


def magnetic_disturbance(rng: np.random.Generator, n_steps: int, active: bool, magnitude: float = 15.0) -> np.ndarray:
    """Localized magnetic interference bursts (e.g. driving near steel structures)."""
    disturbance = np.zeros(n_steps)
    if not active:
        return disturbance
    n_bursts = max(1, n_steps // 400)
    for _ in range(n_bursts):
        start = rng.integers(0, max(1, n_steps - 50))
        length = rng.integers(20, 60)
        end = min(n_steps, start + length)
        disturbance[start:end] += magnitude * rng.uniform(0.5, 1.0)
    return disturbance


def apply_dropout_mask(values: np.ndarray, available_mask: np.ndarray) -> np.ndarray:
    """Set values to NaN wherever the corresponding sensor is unavailable."""
    out = values.astype(float).copy()
    out[~available_mask] = np.nan
    return out
