"""
Runs the ground or drone EKF over a full simulated run and returns the
resulting baseline trajectory. This is the single place both the ML
training pipeline (which needs EKF output to compute residual targets) and
the GUI live simulation (which plays the EKF trajectory back step by step)
go to get "the EKF's answer" for a run.
"""

import numpy as np
import pandas as pd

from navigation.ekf import EKFGround, EKFDrone


def run_ground_ekf(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must contain: timestamp, accel_x, gyro_z, gps_x, gps_y, gps_available,
    gps_accuracy, true_x/true_y (only used to seed the filter's start state).
    Returns a copy of df with added columns: ekf_x, ekf_y, ekf_heading, ekf_speed, ekf_uncertainty
    """
    df = df.reset_index(drop=True)
    n = len(df)
    ekf = EKFGround(x0=df["true_x"].iloc[0], y0=df["true_y"].iloc[0],
                    heading0=df["true_heading"].iloc[0], speed0=df["true_speed"].iloc[0])

    ekf_x = np.zeros(n)
    ekf_y = np.zeros(n)
    ekf_heading = np.zeros(n)
    ekf_speed = np.zeros(n)
    ekf_uncertainty = np.zeros(n)

    timestamps = df["timestamp"].values
    accel_x = df["accel_x"].values
    gyro_z = df["gyro_z"].values
    gps_x = df["gps_x"].values
    gps_y = df["gps_y"].values
    gps_available = df["gps_available"].values.astype(bool)
    gps_accuracy = df["gps_accuracy"].values
    mag_heading = np.arctan2(df["mag_y"].values, df["mag_x"].values)
    heading_noise_std = np.maximum(0.05, 0.06 * df["sensor_noise_level"].values)

    for i in range(n):
        dt = timestamps[i] - timestamps[i - 1] if i > 0 else 0.1
        dt = max(dt, 1e-3)
        state = ekf.predict(gyro_z[i], accel_x[i], dt)
        # Magnetometer heading correction runs every step (it doesn't need
        # GPS), which is what keeps heading from drifting unchecked during
        # a long GPS outage -- see EKFGround.update_heading's docstring.
        state = ekf.update_heading(mag_heading[i], heading_noise_std[i])
        if gps_available[i] and not np.isnan(gps_x[i]) and not np.isnan(gps_y[i]):
            state = ekf.update_gps(gps_x[i], gps_y[i], gps_accuracy[i])
        ekf_x[i], ekf_y[i], ekf_heading[i], ekf_speed[i] = state
        ekf_uncertainty[i] = ekf.position_uncertainty()

    out = df.copy()
    out["ekf_x"] = ekf_x
    out["ekf_y"] = ekf_y
    out["ekf_heading"] = ekf_heading
    out["ekf_speed"] = ekf_speed
    out["ekf_uncertainty"] = ekf_uncertainty
    return out


def run_drone_ekf(df: pd.DataFrame) -> pd.DataFrame:
    """
    df must contain: timestamp, accel_x/y/z, gyro_z, gps_x/y/z, gps_available,
    barometric_altitude, simulated_optical_flow_x/y, true_x/y/z/vx/vy/yaw (seed only).
    Returns a copy of df with added columns: ekf_x, ekf_y, ekf_z, ekf_vx, ekf_vy, ekf_vz,
    ekf_yaw, ekf_uncertainty
    """
    df = df.reset_index(drop=True)
    n = len(df)
    ekf = EKFDrone(x0=df["true_x"].iloc[0], y0=df["true_y"].iloc[0], z0=df["true_z"].iloc[0],
                   vx0=df["true_vx"].iloc[0], vy0=df["true_vy"].iloc[0], vz0=0.0,
                   yaw0=df["true_yaw"].iloc[0])

    cols = ["ekf_x", "ekf_y", "ekf_z", "ekf_vx", "ekf_vy", "ekf_vz", "ekf_yaw"]
    results = {c: np.zeros(n) for c in cols}
    ekf_uncertainty = np.zeros(n)

    timestamps = df["timestamp"].values
    accel_x, accel_y, accel_z = df["accel_x"].values, df["accel_y"].values, df["accel_z"].values
    gyro_z = df["gyro_z"].values
    gps_x, gps_y, gps_z = df["gps_x"].values, df["gps_y"].values, df["gps_z"].values
    gps_available = df["gps_available"].values.astype(bool)
    baro = df["barometric_altitude"].values
    flow_x, flow_y = df["simulated_optical_flow_x"].values, df["simulated_optical_flow_y"].values
    mag_heading = np.arctan2(df["mag_y"].values, df["mag_x"].values)
    heading_noise_std = np.maximum(0.05, 0.06 * df["sensor_noise_level"].values)

    for i in range(n):
        dt = timestamps[i] - timestamps[i - 1] if i > 0 else 0.1
        dt = max(dt, 1e-3)
        state = ekf.predict(gyro_z[i], accel_x[i], accel_y[i], accel_z[i], dt)
        # Magnetometer yaw correction runs every step -- keeps yaw from
        # drifting unchecked during a long GPS outage (see EKFDrone
        # .update_heading's docstring / EKFGround's for the same reasoning).
        state = ekf.update_heading(mag_heading[i], heading_noise_std[i])
        if gps_available[i] and not np.isnan(gps_x[i]) and not np.isnan(gps_y[i]) and not np.isnan(gps_z[i]):
            state = ekf.update_gps(gps_x[i], gps_y[i], gps_z[i])
        ekf.update_barometer(baro[i])
        if not np.isnan(flow_x[i]) and not np.isnan(flow_y[i]):
            ekf.update_optical_flow(flow_x[i], flow_y[i])
        state = ekf.state
        for c, v in zip(cols, state):
            results[c][i] = v
        ekf_uncertainty[i] = ekf.position_uncertainty()

    out = df.copy()
    for c in cols:
        out[c] = results[c]
    out["ekf_uncertainty"] = ekf_uncertainty
    return out
