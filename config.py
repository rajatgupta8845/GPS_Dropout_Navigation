"""
Central configuration for NavAI.

Every tunable constant used across the project (dataset sizes, noise levels,
training hyperparameters, file paths) lives here so nothing is scattered
across modules. Import this module instead of hard-coding numbers elsewhere.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
GENERATED_DATA_DIR = DATA_DIR / "generated"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

GROUND_DATA_PATH = GENERATED_DATA_DIR / "ground_navigation.csv"
DRONE_DATA_PATH = GENERATED_DATA_DIR / "drone_navigation.csv"

GROUND_LSTM_MODEL_PATH = MODELS_DIR / "ground_model.pt"
DRONE_LSTM_MODEL_PATH = MODELS_DIR / "drone_model.pt"
GROUND_RF_MODEL_PATH = MODELS_DIR / "ground_rf_model.pkl"
DRONE_RF_MODEL_PATH = MODELS_DIR / "drone_rf_model.pkl"
GROUND_SCALER_PATH = MODELS_DIR / "scaler_ground.pkl"
DRONE_SCALER_PATH = MODELS_DIR / "scaler_drone.pkl"

DATABASE_PATH = BASE_DIR / "navai.db"

for _dir in (GENERATED_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------
GROUND_ROWS = 50_000
DRONE_ROWS = 50_000

# Sensor sample interval in seconds (10 Hz demo rate keeps CPU-only ML fast)
DT = 0.1

# Number of independent simulated routes/flights each dataset is built from.
# Splitting by run_id (not by row) prevents leakage between train/val/test.
# Deliberately kept high (short-ish runs) rather than few long runs: with
# only ~60 runs, the 15%-of-runs test split is ~9 runs, so a single run that
# happens to draw an unlucky, near-total GPS outage (a real possibility --
# see simulation/gps_dropout.py) can swing the aggregate RMSE wildly. More,
# shorter, independently-randomized runs (closer to the "thousands of
# variations" domain-randomization goal) makes held-out evaluation stable
# without materially increasing total simulation/EKF runtime, which scales
# with total rows, not run count.
GROUND_NUM_RUNS = 200
DRONE_NUM_RUNS = 200

# Fraction of runs assigned to each split
TRAIN_RUN_FRACTION = 0.70
VAL_RUN_FRACTION = 0.15
TEST_RUN_FRACTION = 0.15

# ---------------------------------------------------------------------------
# GPS dropout
# ---------------------------------------------------------------------------
GPS_DROPOUT_MIN = 5      # seconds
GPS_DROPOUT_MAX = 60     # seconds
GPS_DROPOUT_PROBABILITY_PER_RUN = 0.9  # most runs include at least one outage

# ---------------------------------------------------------------------------
# Sensor noise defaults (used unless a scenario overrides them)
# ---------------------------------------------------------------------------
DEFAULT_NOISE = {
    "accel_std": 0.15,          # m/s^2
    "gyro_std": 0.01,           # rad/s
    "mag_std": 2.0,             # microtesla
    "gps_std": 3.0,             # meters (1-sigma)
    "gps_dropout_extra_std": 8.0,
    "imu_bias_accel": 0.05,     # slowly varying bias, m/s^2
    "imu_bias_gyro": 0.005,     # rad/s
    "baro_std": 0.5,            # meters
    "baro_drift_per_sec": 0.01,
    "speed_sensor_std": 0.2,    # m/s
    "sampling_jitter_std": 0.01,  # seconds
}

# ---------------------------------------------------------------------------
# Sequence / ML
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 20

LEARNING_RATE = 0.001
BATCH_SIZE = 64
EPOCHS = 50
EARLY_STOPPING_PATIENCE = 8
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 5.0

LSTM_HIDDEN_SIZE = 64
LSTM_DROPOUT = 0.2
DENSE_HIDDEN_SIZE = 32

# Loss weights: total = pos + w_vel*vel + w_smooth*smooth + w_drift*drift (+ w_alt*alt for drone)
LOSS_WEIGHTS = {
    "velocity": 0.15,
    "smoothness": 0.05,
    "drift": 0.10,
    "altitude": 0.10,
}

# ---------------------------------------------------------------------------
# Ground feature / target columns
# ---------------------------------------------------------------------------
GROUND_RAW_FEATURE_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "mag_x", "mag_y", "mag_z",
    "speed_sensor", "imu_temperature",
]

GROUND_ENGINEERED_FEATURE_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "mag_x", "mag_y", "mag_z",
    "speed_sensor", "heading_est", "delta_time",
    "acceleration_magnitude", "gyro_magnitude", "magnetic_magnitude",
    "rolling_accel_mean", "rolling_accel_std",
    "rolling_gyro_mean", "rolling_gyro_std",
    "speed_change", "heading_change", "estimated_distance",
    "gps_age", "gps_dropout_duration", "sensor_noise_level",
    "motion_state_encoded", "road_type_encoded",
]

GROUND_TARGET_COLUMNS = ["error_x", "error_y"]

MOTION_STATES = ["accelerating", "braking", "constant", "stopped", "turning"]
ROAD_TYPES = ["straight", "left_turn", "right_turn", "hill_up", "hill_down", "tunnel", "pothole"]

# ---------------------------------------------------------------------------
# Drone feature / target columns
# ---------------------------------------------------------------------------
DRONE_RAW_FEATURE_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "mag_x", "mag_y", "mag_z",
    "barometric_altitude",
    "simulated_optical_flow_x", "simulated_optical_flow_y",
    "simulated_visual_velocity", "simulated_depth",
]

DRONE_ENGINEERED_FEATURE_COLUMNS = [
    "accel_x", "accel_y", "accel_z",
    "gyro_x", "gyro_y", "gyro_z",
    "mag_x", "mag_y", "mag_z",
    "delta_time",
    "vertical_acceleration", "horizontal_acceleration",
    "barometric_altitude", "barometric_rate",
    "optical_flow_x", "optical_flow_y", "visual_velocity",
    "roll", "pitch", "yaw",
    "wind_magnitude", "vertical_velocity", "horizontal_velocity", "depth",
    "gps_age", "gps_dropout_duration", "sensor_noise_level",
    "flight_mode_encoded",
]

DRONE_TARGET_COLUMNS = ["error_x", "error_y", "error_z"]

FLIGHT_MODES = ["hover", "climb", "descend", "forward", "translate", "turn"]

# ---------------------------------------------------------------------------
# Scenario library (progressively harder demo conditions)
# ---------------------------------------------------------------------------
SCENARIOS = {
    "scenario_1_clean": {"noise_multiplier": 0.2, "dropout_multiplier": 0.0, "mag_interference": False},
    "scenario_2_mild_noise": {"noise_multiplier": 0.6, "dropout_multiplier": 0.5, "mag_interference": False},
    "scenario_3_gps_outage": {"noise_multiplier": 0.6, "dropout_multiplier": 2.0, "mag_interference": False},
    "scenario_4_heavy_vibration": {"noise_multiplier": 2.0, "dropout_multiplier": 0.5, "mag_interference": False},
    "scenario_5_magnetic_interference": {"noise_multiplier": 0.8, "dropout_multiplier": 0.5, "mag_interference": True},
    "scenario_6_multi_degradation": {"noise_multiplier": 2.2, "dropout_multiplier": 2.0, "mag_interference": True},
}
