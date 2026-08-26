"""
Synthetic ground-vehicle (car) navigation data generator.

There is no real GPS/IMU hardware available for this project, so this module
invents a plausible vehicle route (straights, turns, hills, stop-start
traffic, potholes, a tunnel) and derives realistic, noisy IMU/GPS/magnetometer
readings from the underlying "true" trajectory. The true trajectory is kept
in the dataset (true_x, true_y, ...) purely so we can measure how good our
navigation algorithms are later -- a real system would never have access to
it.
"""

import numpy as np
import pandas as pd

import config
from simulation.sensor_noise import gaussian_noise, random_walk_bias, magnetic_disturbance, sampling_jitter
from simulation.gps_dropout import generate_dropout_schedule
from simulation.scenarios import get_scenario_params, pick_scenario

GRAVITY = 9.81

# (road_type, motion_state, target_speed_m_s, turn_rate_rad_s, weight)
SEGMENT_LIBRARY = [
    ("straight", "constant", 12.0, 0.0, 3),
    ("straight", "accelerating", 16.0, 0.0, 2),
    ("straight", "braking", 4.0, 0.0, 2),
    ("left_turn", "turning", 8.0, 0.35, 2),
    ("right_turn", "turning", 8.0, -0.35, 2),
    ("hill_up", "constant", 9.0, 0.0, 1),
    ("hill_down", "constant", 14.0, 0.0, 1),
    ("tunnel", "constant", 11.0, 0.0, 1),
    ("pothole", "constant", 10.0, 0.0, 1),
    ("straight", "stopped", 0.0, 0.0, 1),
]


def _build_segment_plan(rng: np.random.Generator, n_steps: int):
    weights = np.array([s[4] for s in SEGMENT_LIBRARY], dtype=float)
    weights /= weights.sum()

    road_type = np.empty(n_steps, dtype=object)
    motion_state = np.empty(n_steps, dtype=object)
    target_speed = np.zeros(n_steps)
    turn_rate = np.zeros(n_steps)

    i = 0
    while i < n_steps:
        idx = rng.choice(len(SEGMENT_LIBRARY), p=weights)
        r_type, m_state, speed, turn, _ = SEGMENT_LIBRARY[idx]
        length = int(rng.integers(30, 120))
        end = min(n_steps, i + length)
        road_type[i:end] = r_type
        motion_state[i:end] = m_state
        target_speed[i:end] = speed * rng.uniform(0.85, 1.15)
        turn_rate[i:end] = turn * rng.uniform(0.8, 1.2)
        i = end

    return road_type, motion_state, target_speed, turn_rate


def simulate_ground_run(rng: np.random.Generator, run_id: int, n_steps: int, dt: float = config.DT,
                         scenario_name: str | None = None) -> pd.DataFrame:
    """Simulate one complete vehicle trip and return its raw sensor dataframe."""
    if scenario_name is None:
        scenario_name = pick_scenario(rng)
    scenario = get_scenario_params(scenario_name)
    noise_mult = scenario["noise_multiplier"]
    dropout_mult = scenario["dropout_multiplier"]
    mag_interference = scenario["mag_interference"]
    noise = config.DEFAULT_NOISE

    road_type, motion_state, target_speed, turn_rate = _build_segment_plan(rng, n_steps)

    # --- Smooth true kinematics -------------------------------------------------
    true_speed = np.zeros(n_steps)
    true_heading = np.zeros(n_steps)
    true_x = np.zeros(n_steps)
    true_y = np.zeros(n_steps)

    speed = 0.0
    heading = rng.uniform(-np.pi, np.pi)
    max_accel, max_decel = 2.5, 4.0
    for i in range(n_steps):
        desired = target_speed[i]
        if desired > speed:
            speed = min(desired, speed + max_accel * dt)
        else:
            speed = max(desired, speed - max_decel * dt)
        heading += turn_rate[i] * dt
        true_speed[i] = speed
        true_heading[i] = heading
        if i == 0:
            true_x[i] = 0.0
            true_y[i] = 0.0
        else:
            true_x[i] = true_x[i - 1] + speed * np.cos(heading) * dt
            true_y[i] = true_y[i - 1] + speed * np.sin(heading) * dt

    # --- Derive IMU signals from true kinematics --------------------------------
    accel_forward = np.gradient(true_speed, dt)
    accel_lateral = true_speed * turn_rate
    yaw_rate = turn_rate

    vibration_mult = np.where(road_type == "pothole", 4.0, 1.0)
    vibration_mult = vibration_mult * np.where(road_type == "tunnel", 1.5, 1.0)

    # Each run gets its own roughly-constant IMU bias (like a real sensor's
    # factory offset) that drifts only slowly -- this is what makes dead
    # reckoning/EKF drift SYSTEMATIC (and therefore learnable by the ML
    # residual model) rather than a pure zero-mean random walk.
    accel_bias_start = rng.normal(0.0, noise["imu_bias_accel"] * noise_mult)
    gyro_bias_start = rng.normal(0.0, noise["imu_bias_gyro"] * noise_mult)

    accel_x = accel_forward + gaussian_noise(rng, n_steps, noise["accel_std"] * noise_mult * vibration_mult)
    accel_x += random_walk_bias(rng, n_steps, noise["imu_bias_accel"] * 0.02, start=accel_bias_start)
    accel_y = accel_lateral + gaussian_noise(rng, n_steps, noise["accel_std"] * noise_mult * vibration_mult)
    accel_z = GRAVITY + gaussian_noise(rng, n_steps, noise["accel_std"] * noise_mult * vibration_mult * 1.5)

    gyro_z = yaw_rate + gaussian_noise(rng, n_steps, noise["gyro_std"] * noise_mult)
    gyro_z += random_walk_bias(rng, n_steps, noise["imu_bias_gyro"] * 0.02, start=gyro_bias_start)
    gyro_x = gaussian_noise(rng, n_steps, noise["gyro_std"] * noise_mult * vibration_mult)
    gyro_y = gaussian_noise(rng, n_steps, noise["gyro_std"] * noise_mult * vibration_mult)

    mag_base = 45.0
    disturbance = magnetic_disturbance(rng, n_steps, active=mag_interference)
    mag_x = mag_base * np.cos(true_heading) + gaussian_noise(rng, n_steps, noise["mag_std"] * noise_mult) + disturbance
    mag_y = mag_base * np.sin(true_heading) + gaussian_noise(rng, n_steps, noise["mag_std"] * noise_mult) + disturbance
    mag_z = gaussian_noise(rng, n_steps, noise["mag_std"] * noise_mult * 0.5)

    speed_sensor = np.clip(true_speed + gaussian_noise(rng, n_steps, noise["speed_sensor_std"] * noise_mult), 0, None)
    imu_temperature = 28.0 + random_walk_bias(rng, n_steps, 0.01) + gaussian_noise(rng, n_steps, 0.1)

    # --- GPS ---------------------------------------------------------------------
    gps_available, gps_dropout_duration = generate_dropout_schedule(rng, n_steps, dt, dropout_multiplier=dropout_mult)
    tunnel_mask = road_type == "tunnel"
    gps_available = gps_available & ~tunnel_mask
    running = 0.0
    for i in range(n_steps):
        if gps_available[i]:
            running = 0.0
        else:
            running += dt
        gps_dropout_duration[i] = running

    gps_std = noise["gps_std"] * noise_mult
    gps_x = true_x + gaussian_noise(rng, n_steps, gps_std)
    gps_y = true_y + gaussian_noise(rng, n_steps, gps_std)
    gps_accuracy = np.full(n_steps, gps_std) + np.abs(gaussian_noise(rng, n_steps, 0.5))
    gps_x[~gps_available] = np.nan
    gps_y[~gps_available] = np.nan
    gps_accuracy[~gps_available] = np.nan

    timestamps = sampling_jitter(rng, n_steps, dt, noise["sampling_jitter_std"] * noise_mult)

    df = pd.DataFrame({
        "run_id": run_id,
        "scenario": scenario_name,
        "timestamp": timestamps,
        "true_x": true_x,
        "true_y": true_y,
        "true_heading": true_heading,
        "true_speed": true_speed,
        "gps_x": gps_x,
        "gps_y": gps_y,
        "gps_accuracy": gps_accuracy,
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
        "speed_sensor": speed_sensor,
        "imu_temperature": imu_temperature,
        "motion_state": motion_state,
        "road_type": road_type,
        "gps_dropout_duration": gps_dropout_duration,
        "sensor_noise_level": noise_mult,
    })
    return df


def generate_ground_dataset(n_rows: int = config.GROUND_ROWS, num_runs: int = config.GROUND_NUM_RUNS,
                             seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Generate the full multi-run ground navigation dataset."""
    master_rng = np.random.default_rng(seed)
    steps_per_run = max(200, n_rows // num_runs)

    runs = []
    for run_id in range(num_runs):
        run_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
        n_steps = int(steps_per_run * run_rng.uniform(0.7, 1.3))
        df = simulate_ground_run(run_rng, run_id, n_steps)
        runs.append(df)

    dataset = pd.concat(runs, ignore_index=True)
    return dataset


if __name__ == "__main__":
    data = generate_ground_dataset()
    print(f"Generated {len(data)} rows across {data['run_id'].nunique()} runs")
    print(data.head())
