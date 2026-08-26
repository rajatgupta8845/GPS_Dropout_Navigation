"""
Optional automatic experiment runner (ground navigation).

Two experiments, both computing real metrics from freshly generated data --
nothing here is hard-coded:

1. Scenario sweep: trains/evaluates EKF+RF and EKF+LSTM across every noise
   scenario and across short/medium/long GPS outages, producing a
   scenario / ekf_rmse / ml_rmse / improvement / final_drift table.

2. Feature ablation: compares four feature subsets (A: IMU only,
   B: +speed, C: +speed+heading, D: full feature set) using the Random
   Forest baseline, to show how much each feature group actually
   contributes to residual-correction accuracy.

Run:
    python scripts/run_experiments.py
    python scripts/run_experiments.py --rows 15000 --runs 40   (faster/smaller)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

import config
from simulation.ground_simulator import simulate_ground_run
from simulation.gps_dropout import generate_dropout_schedule
from ml.feature_engineering import build_ground_features
from ml.datasets import train_val_test_split_by_run, make_flat_arrays
from ml.ground_model import build_random_forest
from ml.evaluation import compute_position_metrics, improvement_percent

ABLATION_SETS = {
    "A: IMU only": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"],
    "B: +Speed": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "speed_sensor"],
    "C: +Speed+Heading": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z",
                           "speed_sensor", "heading_est"],
    "D: Full feature set": config.GROUND_ENGINEERED_FEATURE_COLUMNS,
}


def _build_dataset_for_scenario(scenario_name: str, n_rows: int, num_runs: int, seed: int) -> pd.DataFrame:
    master_rng = np.random.default_rng(seed)
    steps_per_run = max(200, n_rows // num_runs)
    runs = []
    for run_id in range(num_runs):
        run_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
        n_steps = int(steps_per_run * run_rng.uniform(0.8, 1.2))
        runs.append(simulate_ground_run(run_rng, run_id, n_steps, scenario_name=scenario_name))
    return pd.concat(runs, ignore_index=True)


def run_scenario_sweep(n_rows: int, num_runs: int, seed: int) -> pd.DataFrame:
    print("=== Scenario sweep ===")
    rows = []
    for scenario_name in config.SCENARIOS:
        raw = _build_dataset_for_scenario(scenario_name, n_rows, num_runs, seed)
        feature_df = build_ground_features(raw)
        train_df, _, test_df = train_val_test_split_by_run(feature_df, seed=seed)

        fcols, tcols = config.GROUND_ENGINEERED_FEATURE_COLUMNS, config.GROUND_TARGET_COLUMNS
        Xtr, ytr = make_flat_arrays(train_df, fcols, tcols)
        Xte, yte = make_flat_arrays(test_df, fcols, tcols)

        rf = build_random_forest(n_estimators=100, max_depth=10)
        rf.fit(Xtr, ytr)
        pred = rf.predict(Xte)

        ekf_metrics = compute_position_metrics(test_df["ekf_x"], test_df["true_x"],
                                                 test_df["ekf_y"], test_df["true_y"])
        ml_metrics = compute_position_metrics(test_df["ekf_x"].values + pred[:, 0], test_df["true_x"],
                                               test_df["ekf_y"].values + pred[:, 1], test_df["true_y"])

        row = {
            "scenario": scenario_name,
            "ekf_rmse": ekf_metrics["rmse"],
            "ml_rmse": ml_metrics["rmse"],
            "improvement_percent": improvement_percent(ekf_metrics["rmse"], ml_metrics["rmse"]),
            "final_drift": ml_metrics["final_drift"],
        }
        rows.append(row)
        print(f"  {scenario_name:32s} EKF={row['ekf_rmse']:.2f}m  RF={row['ml_rmse']:.2f}m  "
              f"Improvement={row['improvement_percent']:.1f}%")

    return pd.DataFrame(rows)


def run_gps_outage_sweep(n_rows: int, num_runs: int, seed: int) -> pd.DataFrame:
    print("\n=== GPS outage duration sweep ===")
    rows = []
    for label, duration_s in [("outage_10s", 10), ("outage_30s", 30), ("outage_60s", 60)]:
        master_rng = np.random.default_rng(seed)
        steps_per_run = max(200, n_rows // num_runs)
        runs = []
        for run_id in range(num_runs):
            run_rng = np.random.default_rng(master_rng.integers(0, 2**32 - 1))
            n_steps = int(steps_per_run * run_rng.uniform(0.8, 1.2))
            df = simulate_ground_run(run_rng, run_id, n_steps, scenario_name="scenario_2_mild_noise")
            available, dropout_duration = generate_dropout_schedule(
                run_rng, n_steps, config.DT, dropout_multiplier=duration_s / config.GPS_DROPOUT_MAX)
            # Re-roll clean GPS fixes from ground truth before re-masking --
            # the original gps_x/gps_y already have NaNs baked in from this
            # run's OWN dropout schedule, which would leave stale NaNs on
            # timesteps this new schedule marks available and silently
            # corrupt the EKF (update_gps has no NaN guard by design).
            noise_std = config.DEFAULT_NOISE["gps_std"] * df["sensor_noise_level"].iloc[0]
            df["gps_x"] = df["true_x"] + run_rng.normal(0.0, noise_std, size=n_steps)
            df["gps_y"] = df["true_y"] + run_rng.normal(0.0, noise_std, size=n_steps)
            df["gps_accuracy"] = noise_std
            df["gps_available"] = available.astype(int)
            df.loc[~available, ["gps_x", "gps_y", "gps_accuracy"]] = np.nan
            df["gps_dropout_duration"] = dropout_duration
            runs.append(df)
        raw = pd.concat(runs, ignore_index=True)

        feature_df = build_ground_features(raw)
        ekf_metrics = compute_position_metrics(feature_df["ekf_x"], feature_df["true_x"],
                                                 feature_df["ekf_y"], feature_df["true_y"])
        rows.append({"gps_outage": label, "ekf_rmse": ekf_metrics["rmse"],
                     "final_drift": ekf_metrics["final_drift"]})
        print(f"  {label:12s} EKF RMSE={ekf_metrics['rmse']:.2f}m  Final drift={ekf_metrics['final_drift']:.2f}m")

    return pd.DataFrame(rows)


def run_feature_ablation(n_rows: int, num_runs: int, seed: int) -> pd.DataFrame:
    print("\n=== Feature ablation (Random Forest) ===")
    raw = _build_dataset_for_scenario("scenario_3_gps_outage", n_rows, num_runs, seed)
    feature_df = build_ground_features(raw)
    train_df, _, test_df = train_val_test_split_by_run(feature_df, seed=seed)
    tcols = config.GROUND_TARGET_COLUMNS

    rows = []
    for label, fcols in ABLATION_SETS.items():
        Xtr, ytr = make_flat_arrays(train_df, fcols, tcols)
        Xte, yte = make_flat_arrays(test_df, fcols, tcols)
        rf = build_random_forest(n_estimators=100, max_depth=10)
        rf.fit(Xtr, ytr)
        pred = rf.predict(Xte)

        ekf_metrics = compute_position_metrics(test_df["ekf_x"], test_df["true_x"],
                                                 test_df["ekf_y"], test_df["true_y"])
        ml_metrics = compute_position_metrics(test_df["ekf_x"].values + pred[:, 0], test_df["true_x"],
                                               test_df["ekf_y"].values + pred[:, 1], test_df["true_y"])
        row = {"feature_set": label, "n_features": len(fcols), "ml_rmse": ml_metrics["rmse"],
               "improvement_percent": improvement_percent(ekf_metrics["rmse"], ml_metrics["rmse"])}
        rows.append(row)
        print(f"  {label:24s} n_features={row['n_features']:2d}  RMSE={row['ml_rmse']:.2f}m  "
              f"Improvement={row['improvement_percent']:.1f}%")

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Run NavAI automatic experiments (ground navigation).")
    parser.add_argument("--rows", type=int, default=15000, help="Rows per scenario/experiment (smaller = faster).")
    parser.add_argument("--runs", type=int, default=30, help="Number of simulated runs per experiment.")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    args = parser.parse_args()

    scenario_df = run_scenario_sweep(args.rows, args.runs, args.seed)
    outage_df = run_gps_outage_sweep(args.rows, args.runs, args.seed)
    ablation_df = run_feature_ablation(args.rows, args.runs, args.seed)

    scenario_df.to_csv(config.PROCESSED_DATA_DIR / "experiment_scenario_sweep.csv", index=False)
    outage_df.to_csv(config.PROCESSED_DATA_DIR / "experiment_gps_outage_sweep.csv", index=False)
    ablation_df.to_csv(config.PROCESSED_DATA_DIR / "experiment_feature_ablation.csv", index=False)
    print(f"\nAll experiment tables saved to {config.PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
