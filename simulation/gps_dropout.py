"""
Generates GPS-denied intervals for a simulated run.

A "dropout schedule" is simply a boolean array (True = GPS available) plus
a parallel array telling every timestep how long the current outage has
lasted so far (0 while GPS is available). Both the EKF and the ML feature
pipeline consume gps_dropout_duration directly.
"""

import numpy as np

import config


def generate_dropout_schedule(
    rng: np.random.Generator,
    n_steps: int,
    dt: float,
    dropout_multiplier: float = 1.0,
    probability: float = config.GPS_DROPOUT_PROBABILITY_PER_RUN,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (gps_available, gps_dropout_duration) arrays of length n_steps.

    dropout_multiplier scales both how many outages occur and how long they
    last, so a "scenario_3_gps_outage" config can request harsher outages
    than "scenario_1_clean" without duplicating this function.
    """
    gps_available = np.ones(n_steps, dtype=bool)

    if dropout_multiplier > 0 and rng.random() < probability:
        n_outages = rng.integers(1, max(2, int(3 * dropout_multiplier) + 1))
        for _ in range(n_outages):
            duration_s = rng.uniform(config.GPS_DROPOUT_MIN, config.GPS_DROPOUT_MAX) * dropout_multiplier
            duration_steps = max(1, int(duration_s / dt))
            if n_steps - duration_steps <= 1:
                continue
            start = rng.integers(0, n_steps - duration_steps)
            end = min(n_steps, start + duration_steps)
            gps_available[start:end] = False

    gps_dropout_duration = np.zeros(n_steps)
    running = 0.0
    for i in range(n_steps):
        if gps_available[i]:
            running = 0.0
        else:
            running += dt
        gps_dropout_duration[i] = running

    return gps_available, gps_dropout_duration
