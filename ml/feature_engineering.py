"""
Turns raw simulated sensor logs into the feature table the ML models train
on, following the architecture in README.md section "Critical Design
Principle":

    sensors -> EKF (classical baseline) -> ML learns the EKF's residual error

For every run we:
  1. Run the classical EKF (navigation/sensor_fusion.py) to get a baseline
     trajectory (ekf_x, ekf_y[, ekf_z]).
  2. Compute the residual target the ML models are actually trained to
     predict:  error = true_position - ekf_position.
  3. Build hand-crafted features (magnitudes, rolling statistics, deltas,
     categorical encodings, "how long since GPS was last seen", etc.) from
     information that would genuinely be available at inference time (i.e.
     never from the true_* ground-truth columns).

Nothing here trains directly on raw latitude/longitude-style coordinates --
positions are already local Cartesian meters from the simulator, which is
the "local coordinate system" required for the demo.
"""

import numpy as np
import pandas as pd

import config
from navigation.sensor_fusion import run_ground_ekf, run_drone_ekf
from navigation.dead_reckoning import dead_reckon_ground, dead_reckon_drone

ROLLING_WINDOW = 10
GRAVITY = 9.81


def _encode(series: pd.Series, categories: list[str]) -> pd.Series:
    mapping = {name: i for i, name in enumerate(categories)}
    return series.map(mapping).fillna(-1).astype(int)


def build_ground_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Run the EKF per run and build the full ground feature table."""
    processed_runs = []
    for run_id, run_df in raw_df.groupby("run_id", sort=False):
        run_df = run_df.sort_values("timestamp").reset_index(drop=True)
        run_df = run_ground_ekf(run_df)

        dr_x, dr_y, _, _ = dead_reckon_ground(
            run_df["accel_x"].values, run_df["gyro_z"].values, config.DT,
            run_df["true_x"].iloc[0], run_df["true_y"].iloc[0], run_df["true_heading"].iloc[0])
        run_df["dr_x"], run_df["dr_y"] = dr_x, dr_y

        dt = run_df["timestamp"].diff().fillna(config.DT).clip(lower=1e-3)

        run_df["delta_time"] = dt
        run_df["acceleration_magnitude"] = np.sqrt(
            run_df["accel_x"] ** 2 + run_df["accel_y"] ** 2 + run_df["accel_z"] ** 2)
        run_df["gyro_magnitude"] = np.sqrt(
            run_df["gyro_x"] ** 2 + run_df["gyro_y"] ** 2 + run_df["gyro_z"] ** 2)
        run_df["magnetic_magnitude"] = np.sqrt(
            run_df["mag_x"] ** 2 + run_df["mag_y"] ** 2 + run_df["mag_z"] ** 2)

        run_df["rolling_accel_mean"] = run_df["acceleration_magnitude"].rolling(
            ROLLING_WINDOW, min_periods=1).mean()
        run_df["rolling_accel_std"] = run_df["acceleration_magnitude"].rolling(
            ROLLING_WINDOW, min_periods=1).std().fillna(0.0)
        run_df["rolling_gyro_mean"] = run_df["gyro_magnitude"].rolling(
            ROLLING_WINDOW, min_periods=1).mean()
        run_df["rolling_gyro_std"] = run_df["gyro_magnitude"].rolling(
            ROLLING_WINDOW, min_periods=1).std().fillna(0.0)

        run_df["speed_change"] = run_df["ekf_speed"].diff().fillna(0.0)
        run_df["heading_change"] = run_df["ekf_heading"].diff().fillna(0.0)
        run_df["heading_est"] = run_df["ekf_heading"]
        run_df["estimated_distance"] = (run_df["speed_sensor"] * dt).cumsum()

        run_df["gps_age"] = run_df["gps_dropout_duration"]
        run_df["motion_state_encoded"] = _encode(run_df["motion_state"], config.MOTION_STATES)
        run_df["road_type_encoded"] = _encode(run_df["road_type"], config.ROAD_TYPES)

        run_df["error_x"] = run_df["true_x"] - run_df["ekf_x"]
        run_df["error_y"] = run_df["true_y"] - run_df["ekf_y"]

        processed_runs.append(run_df)

    result = pd.concat(processed_runs, ignore_index=True)
    keep_cols = ["run_id", "scenario", "timestamp"] + config.GROUND_ENGINEERED_FEATURE_COLUMNS \
        + config.GROUND_TARGET_COLUMNS \
        + ["ekf_x", "ekf_y", "ekf_heading", "true_x", "true_y", "true_heading",
           "dr_x", "dr_y", "gps_available"]
    return result[keep_cols]


def build_drone_features(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Run the EKF per run and build the full drone feature table."""
    processed_runs = []
    for run_id, run_df in raw_df.groupby("run_id", sort=False):
        run_df = run_df.sort_values("timestamp").reset_index(drop=True)
        run_df = run_drone_ekf(run_df)

        dr_x, dr_y, dr_z, _ = dead_reckon_drone(
            run_df["accel_x"].values, run_df["accel_y"].values, run_df["accel_z"].values,
            run_df["gyro_z"].values, config.DT,
            run_df["true_x"].iloc[0], run_df["true_y"].iloc[0], run_df["true_z"].iloc[0],
            run_df["true_yaw"].iloc[0])
        run_df["dr_x"], run_df["dr_y"], run_df["dr_z"] = dr_x, dr_y, dr_z

        dt = run_df["timestamp"].diff().fillna(config.DT).clip(lower=1e-3)
        run_df["delta_time"] = dt

        run_df["vertical_acceleration"] = run_df["accel_z"] - GRAVITY
        run_df["horizontal_acceleration"] = np.sqrt(run_df["accel_x"] ** 2 + run_df["accel_y"] ** 2)
        run_df["barometric_rate"] = run_df["barometric_altitude"].diff().fillna(0.0) / dt

        run_df["optical_flow_x"] = run_df["simulated_optical_flow_x"]
        run_df["optical_flow_y"] = run_df["simulated_optical_flow_y"]
        run_df["visual_velocity"] = run_df["simulated_visual_velocity"]
        run_df["depth"] = run_df["simulated_depth"].fillna(-1.0)

        # Attitude is not directly observed; roll/pitch are dead-reckoned from
        # gyro (drift-prone, like a real attitude estimator without a filter),
        # yaw comes from the EKF state.
        run_df["roll"] = (run_df["gyro_x"] * dt).cumsum()
        run_df["pitch"] = (run_df["gyro_y"] * dt).cumsum()
        run_df["yaw"] = run_df["ekf_yaw"]

        run_df["wind_magnitude"] = np.sqrt(
            run_df["wind_x"] ** 2 + run_df["wind_y"] ** 2 + run_df["wind_z"] ** 2)
        run_df["vertical_velocity"] = run_df["ekf_vz"]
        run_df["horizontal_velocity"] = np.sqrt(run_df["ekf_vx"] ** 2 + run_df["ekf_vy"] ** 2)

        run_df["gps_age"] = run_df["gps_dropout_duration"]
        run_df["flight_mode_encoded"] = _encode(run_df["motion_mode"], config.FLIGHT_MODES)

        run_df["error_x"] = run_df["true_x"] - run_df["ekf_x"]
        run_df["error_y"] = run_df["true_y"] - run_df["ekf_y"]
        run_df["error_z"] = run_df["true_z"] - run_df["ekf_z"]

        processed_runs.append(run_df)

    result = pd.concat(processed_runs, ignore_index=True)
    keep_cols = ["run_id", "scenario", "timestamp"] + config.DRONE_ENGINEERED_FEATURE_COLUMNS \
        + config.DRONE_TARGET_COLUMNS \
        + ["ekf_x", "ekf_y", "ekf_z", "ekf_vx", "ekf_vy", "ekf_vz",
           "true_x", "true_y", "true_z", "true_vx", "true_vy", "true_vz",
           "dr_x", "dr_y", "dr_z", "gps_available"]
    return result[keep_cols]
