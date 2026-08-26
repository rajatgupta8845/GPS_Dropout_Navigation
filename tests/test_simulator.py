"""Tests for the synthetic ground/drone data simulators and GPS dropout logic."""

import numpy as np
import pytest

from simulation.ground_simulator import simulate_ground_run, generate_ground_dataset
from simulation.drone_simulator import simulate_drone_run, generate_drone_dataset
from simulation.gps_dropout import generate_dropout_schedule


def test_ground_run_has_expected_columns():
    rng = np.random.default_rng(0)
    df = simulate_ground_run(rng, run_id=0, n_steps=200)
    expected = {"true_x", "true_y", "gps_x", "gps_y", "gps_available",
                "accel_x", "gyro_z", "motion_state", "road_type", "gps_dropout_duration"}
    assert expected.issubset(df.columns)
    assert len(df) == 200


def test_ground_run_gps_dropout_produces_nan():
    rng = np.random.default_rng(1)
    df = simulate_ground_run(rng, run_id=0, n_steps=400, scenario_name="scenario_3_gps_outage")
    unavailable = df[df["gps_available"] == 0]
    assert unavailable["gps_x"].isna().all()
    assert unavailable["gps_y"].isna().all()


def test_ground_run_true_position_has_no_missing_values():
    rng = np.random.default_rng(2)
    df = simulate_ground_run(rng, run_id=0, n_steps=300)
    assert df["true_x"].isna().sum() == 0
    assert df["true_y"].isna().sum() == 0


def test_generate_ground_dataset_multiple_runs():
    df = generate_ground_dataset(n_rows=1500, num_runs=5, seed=42)
    assert df["run_id"].nunique() == 5
    assert len(df) > 0


def test_drone_run_has_expected_columns():
    rng = np.random.default_rng(3)
    df = simulate_drone_run(rng, run_id=0, n_steps=200)
    expected = {"true_x", "true_y", "true_z", "gps_x", "gps_y", "gps_z",
                "barometric_altitude", "simulated_optical_flow_x", "motion_mode"}
    assert expected.issubset(df.columns)


def test_drone_altitude_never_negative():
    rng = np.random.default_rng(4)
    df = simulate_drone_run(rng, run_id=0, n_steps=300)
    assert (df["true_z"] >= 0).all()


def test_generate_drone_dataset_multiple_runs():
    df = generate_drone_dataset(n_rows=1500, num_runs=5, seed=42)
    assert df["run_id"].nunique() == 5


def test_gps_dropout_schedule_shapes():
    rng = np.random.default_rng(5)
    available, duration = generate_dropout_schedule(rng, n_steps=500, dt=0.1, dropout_multiplier=1.0)
    assert available.shape == (500,)
    assert duration.shape == (500,)
    assert (duration >= 0).all()


def test_gps_dropout_disabled_when_multiplier_zero():
    rng = np.random.default_rng(6)
    available, duration = generate_dropout_schedule(rng, n_steps=200, dt=0.1, dropout_multiplier=0.0)
    assert available.all()
    assert (duration == 0).all()
