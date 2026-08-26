"""Tests for classical dead reckoning and the EKF baselines."""

import numpy as np

from navigation.dead_reckoning import dead_reckon_ground, dead_reckon_drone
from navigation.ekf import EKFGround, EKFDrone
from simulation.ground_simulator import simulate_ground_run
from simulation.drone_simulator import simulate_drone_run
from navigation.sensor_fusion import run_ground_ekf, run_drone_ekf


def test_dead_reckon_ground_zero_input_stays_at_origin():
    n = 50
    x, y, heading, speed = dead_reckon_ground(np.zeros(n), np.zeros(n), dt=0.1)
    assert np.allclose(x, 0.0)
    assert np.allclose(y, 0.0)
    assert np.allclose(speed, 0.0)


def test_dead_reckon_ground_output_shapes():
    n = 100
    x, y, heading, speed = dead_reckon_ground(np.ones(n) * 0.5, np.zeros(n), dt=0.1)
    assert len(x) == len(y) == len(heading) == len(speed) == n


def test_dead_reckon_drifts_more_than_ekf():
    """The whole point of the EKF: it should track ground truth far better than raw dead reckoning."""
    rng = np.random.default_rng(7)
    df = simulate_ground_run(rng, run_id=0, n_steps=800, scenario_name="scenario_3_gps_outage")
    dr_x, dr_y, _, _ = dead_reckon_ground(
        df["accel_x"].values, df["gyro_z"].values, 0.1,
        df["true_x"].iloc[0], df["true_y"].iloc[0], df["true_heading"].iloc[0])
    ekf_df = run_ground_ekf(df)

    dr_error = np.hypot(dr_x - df["true_x"], dr_y - df["true_y"])
    ekf_error = np.hypot(ekf_df["ekf_x"] - df["true_x"], ekf_df["ekf_y"] - df["true_y"])

    assert ekf_error.mean() < dr_error.mean()


def test_ekf_ground_predict_moves_state_forward():
    ekf = EKFGround(x0=0, y0=0, heading0=0, speed0=1.0)
    state = ekf.predict(gyro_z=0.0, accel_x=0.0, dt=1.0)
    assert abs(state[0] - 1.0) < 1e-6


def test_ekf_ground_gps_update_pulls_toward_measurement():
    ekf = EKFGround(x0=0, y0=0, heading0=0, speed0=0)
    ekf.predict(gyro_z=0.0, accel_x=0.0, dt=0.1)
    state = ekf.update_gps(gps_x=10.0, gps_y=10.0, accuracy=1.0)
    assert state[0] > 0
    assert state[1] > 0


def test_dead_reckon_drone_output_shapes():
    n = 60
    x, y, z, yaw = dead_reckon_drone(np.zeros(n), np.zeros(n), np.full(n, 9.81), np.zeros(n), dt=0.1)
    assert len(x) == len(y) == len(z) == len(yaw) == n


def test_drone_ekf_tracks_better_than_dead_reckoning():
    rng = np.random.default_rng(8)
    df = simulate_drone_run(rng, run_id=0, n_steps=800, scenario_name="scenario_3_gps_outage")
    dr_x, dr_y, dr_z, _ = dead_reckon_drone(
        df["accel_x"].values, df["accel_y"].values, df["accel_z"].values, df["gyro_z"].values, 0.1,
        df["true_x"].iloc[0], df["true_y"].iloc[0], df["true_z"].iloc[0], df["true_yaw"].iloc[0])
    ekf_df = run_drone_ekf(df)

    dr_error = np.sqrt((dr_x - df["true_x"]) ** 2 + (dr_y - df["true_y"]) ** 2 + (dr_z - df["true_z"]) ** 2)
    ekf_error = np.sqrt((ekf_df["ekf_x"] - df["true_x"]) ** 2 + (ekf_df["ekf_y"] - df["true_y"]) ** 2
                         + (ekf_df["ekf_z"] - df["true_z"]) ** 2)
    assert ekf_error.mean() < dr_error.mean()
