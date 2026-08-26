"""
Named difficulty scenarios used by the simulators and by the experiment
runner (scripts/run_experiments.py). Each scenario is just a small dict of
multipliers applied on top of config.DEFAULT_NOISE and the GPS dropout
generator, so "harder" scenarios reuse the same simulation code path.
"""

import numpy as np

import config


def list_scenarios() -> list[str]:
    return list(config.SCENARIOS.keys())


def pick_scenario(rng: np.random.Generator) -> str:
    """Pick a random scenario name, used when generating a varied dataset."""
    names = list_scenarios()
    return names[rng.integers(0, len(names))]


def get_scenario_params(name: str) -> dict:
    if name not in config.SCENARIOS:
        raise ValueError(f"Unknown scenario '{name}'. Options: {list_scenarios()}")
    return config.SCENARIOS[name]
