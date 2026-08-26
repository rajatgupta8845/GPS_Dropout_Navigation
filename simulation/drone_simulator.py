"""
Synthetic UAV (drone) navigation data generator.

This module is a NAVIGATION/STATE-ESTIMATION simulator only. It never
computes motor commands and cannot control a real vehicle -- it invents a
plausible 3D flight (hover, climb, forward flight, turns, wind gusts) and
derives noisy IMU/GPS/barometer/optical-flow-like readings from it, the same
way simulation/ground_simulator.py does for cars.
"""

import numpy as np
import pandas as pd

import config
from simulation.sensor_noise import gaussian_noise, random_walk_bias, magnetic_disturbance, sampling_jitter
from simulation.gps_dropout import generate_dropout_schedule
from simulation.scenarios import get_scenario_params, pick_scenario

GRAVITY = 9.81
DEPTH_SENSOR_MAX_RANGE = 15.0  # meters; downward depth camera has limited range

# (mode, target_vx_body, target_vy_body, target_vz, yaw_rate, weight)
SEGMENT_LIBRARY = [
    ("hover", 0.0, 0.0, 0.0, 0.0, 3),
    ("climb", 0.0, 0.0, 2.0, 0.0, 2),
    ("descend", 0.0, 0.0, -1.5, 0.0, 2),
    ("forward", 4.0, 0.0, 0.0, 0.0, 3),
    ("translate", 0.0, 3.0, 0.0, 0.0, 2),
    ("turn", 1.5, 0.0, 0.0, 0.4, 2),
]


def _build_segment_plan(rng: np.random.Generator, n_steps: int):
    weights = np.array([s[5] for s in SEGMENT_LIBRARY], dtype=float)
    weights /= weights.sum()

    flight_mode = np.empty(n_steps, dtype=object)
    target_vx = np.zeros(n_steps)
    target_vy = np.zeros(n_steps)
    target_vz = np.zeros(n_steps)
    yaw_rate_target = np.zeros(n_steps)

    i = 0
    while i < n_steps:
        idx = rng.choice(len(SEGMENT_LIBRARY), p=weights)
        mode, vx, vy, vz, yr, _ = SEGMENT_LIBRARY[idx]
        length = int(rng.integers(30, 100))
        end = min(n_steps, i + length)
        flight_mode[i:end] = mode
        target_vx[i:end] = vx * rng.uniform(0.85, 1.15)
        target_vy[i:end] = vy * rng.uniform(0.85, 1.15)
        target_vz[i:end] = vz * rng.uniform(0.85, 1.15)
        yaw_rate_target[i:end] = yr * rng.uniform(0.8, 1.2)
        i = end

    return flight_mode, target_vx, target_vy, target_vz, yaw_rate_target


def simulate_drone_run(rng: np.random.Generator, run_id: int, n_steps: int, dt: float = config.DT,
                        scenario_name: str | None = None) -> pd.DataFrame:
    """Simulate one complete UAV flight and return its raw sensor dataframe."""
    if scenario_name is None:
        scenario_name = pick_scenario(rng)
    scenario = get_scenario_params(scenario_name)
    noise_mult = scenario["noise_multiplier"]
    dropout_mult = scenario["dropout_multiplier"]
    mag_interference = scenario["mag_interference"]
    noise = config.DEFAULT_NOISE

    flight_mode, target_vx, target_vy, target_vz, yaw_rate_target = _build_segment_plan(rng, n_steps)

    # --- Wind (slowly varying disturbance, part of the "true" environment) -----
    wind_x = random_walk_bias(rng, n_steps, 0.05)
    wind_y = random_walk_bias(rng, n_steps, 0.05)
    wind_z = random_walk_bias(rng, n_steps, 0.02) * 0.3

    vx_body = np.zeros(n_steps)
    vy_body = np.zeros(n_steps)
    vz = np.zeros(n_steps)
    yaw = np.zeros(n_steps)
    true_x = np.zeros(n_steps)
    true_y = np.zeros(n_steps)
    true_z = np.zeros(n_steps)
    true_vx = np.zeros(n_steps)
    true_vy = np.zeros(n_steps)

    cur_vx, cur_vy, cur_vz, cur_yaw = 0.0, 0.0, 0.0, rng.uniform(-np.pi, np.pi)
    max_accel = 1.5
    for i in range(n_steps):
        cur_vx += np.clip(target_vx[i] - cur_vx, -max_accel * dt, max_accel * dt)
        cur_vy += np.clip(target_vy[i] - cur_vy, -max_accel * dt, max_accel * dt)
        cur_vz += np.clip(target_vz[i] - cur_vz, -max_accel * dt, max_accel * dt)
        cur_yaw += yaw_rate_target[i] * dt

        vx_body[i], vy_body[i], vz[i], yaw[i] = cur_vx, cur_vy, cur_vz, cur_yaw

        vx_world = cur_vx * np.cos(cur_yaw) - cur_vy * np.sin(cur_yaw) + wind_x[i]
        vy_world = cur_vx * np.sin(cur_yaw) + cur_vy * np.cos(cur_yaw) + wind_y[i]
        vz_world = cur_vz + wind_z[i]

        true_vx[i] = vx_world
        true_vy[i] = vy_world
        if i == 0:
            true_x[i], true_y[i], true_z[i] = 0.0, 0.0, 5.0
        else:
            true_x[i] = true_x[i - 1] + vx_world * dt
            true_y[i] = true_y[i - 1] + vy_world * dt
            true_z[i] = max(0.0, true_z[i - 1] + vz_world * dt)

    true_vz = np.gradient(true_z, dt)
    roll = np.clip(-0.15 * np.gradient(vy_body, dt), -0.5, 0.5)
    pitch = np.clip(0.15 * np.gradient(vx_body, dt), -0.5, 0.5)

    # --- Derive IMU signals -------------------------------------------------
    # Each flight gets its own roughly-constant IMU bias (like a real
    # sensor's factory offset), which is what makes dead reckoning/EKF drift
    # systematically -- and therefore learnable by the ML residual model --
    # rather than a pure zero-mean random walk.
    accel_bias_x = rng.normal(0.0, noise["imu_bias_accel"] * noise_mult)
    accel_bias_y = rng.normal(0.0, noise["imu_bias_accel"] * noise_mult)
    accel_bias_z = rng.normal(0.0, noise["imu_bias_accel"] * noise_mult)
    gyro_bias_z = rng.normal(0.0, noise["imu_bias_gyro"] * noise_mult)

    accel_x = np.gradient(vx_body, dt) + gaussian_noise(rng, n_steps, noise["accel_std"] * noise_mult)
    accel_x += random_walk_bias(rng, n_steps, noise["imu_bias_accel"] * 0.02, start=accel_bias_x)
    accel_y = np.gradient(vy_body, dt) + gaussian_noise(rng, n_steps, noise["accel_std"] * noise_mult)
    accel_y += random_walk_bias(rng, n_steps, noise["imu_bias_accel"] * 0.02, start=accel_bias_y)
    accel_z = GRAVITY + np.gradient(vz, dt) + gaussian_noise(rng, n_steps, noise["accel_std"] * noise_mult)
    accel_z += random_walk_bias(rng, n_steps, noise["imu_bias_accel"] * 0.02, start=accel_bias_z)

    gyro_x = np.gradient(roll, dt) + gaussian_noise(rng, n_steps, noise["gyro_std"] * noise_mult)
    gyro_y = np.gradient(pitch, dt) + gaussian_noise(rng, n_steps, noise["gyro_std"] * noise_mult)
    gyro_z = yaw_rate_target + gaussian_noise(rng, n_steps, noise["gyro_std"] * noise_mult)
    gyro_z += random_walk_bias(rng, n_steps, noise["imu_bias_gyro"] * 0.02, start=gyro_bias_z)

    mag_base = 45.0
    disturbance = magnetic_disturbance(rng, n_steps, active=mag_interference)
    mag_x = mag_base * np.cos(yaw) + gaussian_noise(rng, n_steps, noise["mag_std"] * noise_mult) + disturbance
    mag_y = mag_base * np.sin(yaw) + gaussian_noise(rng, n_steps, noise["mag_std"] * noise_mult) + disturbance
    mag_z = gaussian_noise(rng, n_steps, noise["mag_std"] * noise_mult * 0.5)

    baro_drift = random_walk_bias(rng, n_steps, noise["baro_drift_per_sec"] * dt)
    barometric_altitude = true_z + baro_drift + gaussian_noise(rng, n_steps, noise["baro_std"] * noise_mult)

    # --- Optical-flow-like visual sensors (degrade during "vision degraded" bursts) ---
    vision_degraded = magnetic_disturbance(rng, n_steps, active=True, magnitude=1.0) > 0
    vision_noise_mult = np.where(vision_degraded, 6.0, 1.0) * noise_mult
    horizontal_speed = np.sqrt(vx_body ** 2 + vy_body ** 2)
    simulated_optical_flow_x = vx_body + gaussian_noise(rng, n_steps, 0.2 * vision_noise_mult)
    simulated_optical_flow_y = vy_body + gaussian_noise(rng, n_steps, 0.2 * vision_noise_mult)
    simulated_visual_velocity = horizontal_speed + gaussian_noise(rng, n_steps, 0.15 * vision_noise_mult)

    simulated_depth = true_z + gaussian_noise(rng, n_steps, 0.1 * noise_mult)
    simulated_depth = np.where(true_z > DEPTH_SENSOR_MAX_RANGE, np.nan, simulated_depth)

    # --- GPS ------------------------------------------------------------------
    gps_available, gps_dropout_duration = generate_dropout_schedule(rng, n_steps, dt, dropout_multiplier=dropout_mult)
    gps_std = noise["gps_std"] * noise_mult
    gps_x = true_x + gaussian_noise(rng, n_steps, gps_std)
    gps_y = true_y + gaussian_noise(rng, n_steps, gps_std)
    gps_z = true_z + gaussian_noise(rng, n_steps, gps_std * 1.5)
    gps_x[~gps_available] = np.nan
    gps_y[~gps_available] = np.nan
    gps_z[~gps_available] = np.nan

    timestamps = sampling_jitter(rng, n_steps, dt, noise["sampling_jitter_std"] * noise_mult)

    df = pd.DataFrame({
        "run_id": run_id,
        "scenario": scenario_name,
        "timestamp": timestamps,
        "true_x": true_x,
        "true_y": true_y,
        "true_z": true_z,
        "true_vx": true_vx,
        "true_vy": true_vy,
        "true_vz": true_vz,
        "true_roll": roll,
        "true_pitch": pitch,
        "true_yaw": yaw,
        "gps_x": gps_x,
        "gps_y": gps_y,
        "gps_z": gps_z,
        "gps_available": gps_available.astype(int),
        "accel_x": accel_x,
        "accel_y": accel_y,
        "accel_z": accel_z,
        "gyro_x": gyro_x,
        "gyro_y": gyro_y,
        "gyro_z": gyro_z,
        "mag_x": mag_x,
        "mag_y": mag_y,
        "mag_z": mag_z,
        "barometric_altitude": barometric_altitude,
        "simulated_optical_flow_x": simulated_optical_flow_x,
        "simulated_optical_flow_y": simulated_optical_flow_y,
        "simulated_visual_velocity": simulated_visual_velocity,
        "simulated_depth": simulated_depth,
        "wind_x": wind_x,
        "wind_y": wind_y,
        "wind_z": wind_z,
        "motion_mode": flight_mode,
        "gps_dropout_duration": gps_dropout_duration,
        "sensor_noise_level": noise_mult,
    })
    return df


def generate_drone_dataset(n_rows: int = config.DRONE_ROWS, num_runs: int = config.DRONE_NUM_RUNS,
                            seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Generate the full multi-run drone navigation dataset."""
    master_rng = np.random.default_rng(seed)
    steps_per_run = max(200, n_rows // num_runs)

    runs = []
    for run_id in range(num_runs):
        run_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
        n_steps = int(steps_per_run * run_rng.uniform(0.7, 1.3))
        df = simulate_drone_run(run_rng, run_id, n_steps)
        runs.append(df)

    dataset = pd.concat(runs, ignore_index=True)
    return dataset


if __name__ == "__main__":
    data = generate_drone_dataset()
    print(f"Generated {len(data)} rows across {data['run_id'].nunique()} runs")
    print(data.head())
