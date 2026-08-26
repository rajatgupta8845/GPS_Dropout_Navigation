"""
Trains both drone-navigation residual-correction models (Random Forest
baseline + LSTM) on data/generated/drone_navigation.csv, evaluates every
method (Dead Reckoning, EKF, EKF+RF, EKF+LSTM) on a held-out set of unseen
flights, prints a full comparison, saves the trained models/scalers, and
logs the result to the SQLite run-history database.

Run:
    python scripts/generate_demo_data.py   (first, if you haven't already)
    python scripts/train_drone_model.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

import config
import database
from ml.feature_engineering import build_drone_features
from ml.datasets import (train_val_test_split_by_run, make_flat_arrays, make_sequences,
                          fit_sequence_scaler, apply_sequence_scaler)
from ml.drone_model import build_random_forest, DroneResidualLSTM
from ml.training import train_random_forest_model, train_lstm_model
from ml.evaluation import compute_position_metrics, compare_methods, improvement_percent, feature_importance


def evaluate_trajectory(name, x, true_x, y, true_y, z=None, true_z=None):
    metrics = compute_position_metrics(x, true_x, y, true_y, pred_z=z, true_z=true_z)
    print(f"{name:16s}  RMSE={metrics['rmse']:.2f}m  Median={metrics['median_error']:.2f}m  "
          f"P95={metrics['p95_error']:.2f}m  FinalDrift={metrics['final_drift']:.2f}m")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the drone navigation residual models.")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--sequence-length", type=int, default=config.SEQUENCE_LENGTH)
    args = parser.parse_args()

    if not config.DRONE_DATA_PATH.exists():
        print(f"No dataset found at {config.DRONE_DATA_PATH}. Run scripts/generate_demo_data.py first.")
        sys.exit(1)

    print("Loading dataset and building features (running the EKF over every flight)...")
    raw_df = pd.read_csv(config.DRONE_DATA_PATH)
    feature_df = build_drone_features(raw_df)
    train_df, val_df, test_df = train_val_test_split_by_run(feature_df)
    print(f"Runs -> train: {train_df['run_id'].nunique()}  val: {val_df['run_id'].nunique()}  "
          f"test: {test_df['run_id'].nunique()}")

    fcols = config.DRONE_ENGINEERED_FEATURE_COLUMNS
    tcols = config.DRONE_TARGET_COLUMNS

    # -------------------- Model 1: Random Forest baseline --------------------
    print("\n--- Training Random Forest baseline ---")
    Xtr, ytr = make_flat_arrays(train_df, fcols, tcols)
    Xte, yte = make_flat_arrays(test_df, fcols, tcols)
    rf_model = build_random_forest()
    train_random_forest_model(rf_model, Xtr, ytr)
    joblib.dump(rf_model, config.DRONE_RF_MODEL_PATH)
    print(f"Random Forest saved to {config.DRONE_RF_MODEL_PATH}")

    importances = feature_importance(rf_model, fcols)
    print("\nTop 8 feature importances:")
    print(importances.head(8).to_string())

    # -------------------- Model 2: LSTM --------------------
    print("\n--- Training LSTM residual corrector ---")
    seq_len = args.sequence_length
    Xtr_seq, ytr_seq, _ = make_sequences(train_df, fcols, tcols, sequence_length=seq_len)
    Xval_seq, yval_seq, _ = make_sequences(val_df, fcols, tcols, sequence_length=seq_len)
    Xte_seq, yte_seq, meta_te = make_sequences(test_df, fcols, tcols, sequence_length=seq_len)

    scaler = fit_sequence_scaler(Xtr_seq)
    joblib.dump(scaler, config.DRONE_SCALER_PATH)
    Xtr_seq_s = apply_sequence_scaler(Xtr_seq, scaler)
    Xval_seq_s = apply_sequence_scaler(Xval_seq, scaler)
    Xte_seq_s = apply_sequence_scaler(Xte_seq, scaler)

    lstm_model = DroneResidualLSTM(input_size=len(fcols))
    lstm_model, history = train_lstm_model(
        lstm_model, Xtr_seq_s, ytr_seq, Xval_seq_s, yval_seq, fcols,
        is_drone=True, epochs=args.epochs, checkpoint_path=config.DRONE_LSTM_MODEL_PATH)
    torch.save(lstm_model.state_dict(), config.DRONE_LSTM_MODEL_PATH)
    print(f"LSTM saved to {config.DRONE_LSTM_MODEL_PATH}")

    lstm_model.eval()
    with torch.no_grad():
        lstm_pred_seq = lstm_model(torch.tensor(Xte_seq_s, dtype=torch.float32)).numpy()
    lstm_pred_last = lstm_pred_seq[:, -1, :]

    merged = meta_te.merge(
        test_df[["run_id", "timestamp", "ekf_x", "ekf_y", "ekf_z", "dr_x", "dr_y", "dr_z",
                 "true_x", "true_y", "true_z"]],
        on=["run_id", "timestamp"], how="left")

    # -------------------- Evaluation: everyone on the SAME held-out rows --------------------
    print("\n--------------------------------")
    print("MODEL EVALUATION (held-out, unseen flights)")
    print("--------------------------------")

    dr_metrics = evaluate_trajectory("Dead Reckoning", merged["dr_x"], merged["true_x"],
                                      merged["dr_y"], merged["true_y"], merged["dr_z"], merged["true_z"])
    ekf_metrics = evaluate_trajectory("EKF", merged["ekf_x"], merged["true_x"],
                                       merged["ekf_y"], merged["true_y"], merged["ekf_z"], merged["true_z"])

    rf_test_subset = test_df.set_index(["run_id", "timestamp"]).loc[
        list(zip(merged["run_id"], merged["timestamp"]))].reset_index()
    rf_pred_matched = rf_model.predict(rf_test_subset[fcols].to_numpy(dtype=float))
    rf_corrected_x = rf_test_subset["ekf_x"].values + rf_pred_matched[:, 0]
    rf_corrected_y = rf_test_subset["ekf_y"].values + rf_pred_matched[:, 1]
    rf_corrected_z = rf_test_subset["ekf_z"].values + rf_pred_matched[:, 2]
    rf_metrics = evaluate_trajectory("EKF + RF", rf_corrected_x, rf_test_subset["true_x"].values,
                                      rf_corrected_y, rf_test_subset["true_y"].values,
                                      rf_corrected_z, rf_test_subset["true_z"].values)

    lstm_corrected_x = merged["ekf_x"].values + lstm_pred_last[:, 0]
    lstm_corrected_y = merged["ekf_y"].values + lstm_pred_last[:, 1]
    lstm_corrected_z = merged["ekf_z"].values + lstm_pred_last[:, 2]
    lstm_metrics = evaluate_trajectory("EKF + LSTM", lstm_corrected_x, merged["true_x"].values,
                                        lstm_corrected_y, merged["true_y"].values,
                                        lstm_corrected_z, merged["true_z"].values)

    print(f"\nRF  RMSE improvement over EKF:   {improvement_percent(ekf_metrics['rmse'], rf_metrics['rmse']):.2f}%")
    print(f"LSTM RMSE improvement over EKF: {improvement_percent(ekf_metrics['rmse'], lstm_metrics['rmse']):.2f}%")

    comparison = compare_methods({
        "Dead Reckoning": dr_metrics, "EKF": ekf_metrics,
        "EKF + RF": rf_metrics, "EKF + LSTM": lstm_metrics,
    })
    comparison.to_csv(config.PROCESSED_DATA_DIR / "drone_model_comparison.csv", index=False)
    print(f"\nComparison table saved to {config.PROCESSED_DATA_DIR / 'drone_model_comparison.csv'}")

    # -------------------- Loss curve --------------------
    epochs_x = [h["epoch"] for h in history]
    plt.figure(figsize=(7, 4))
    plt.plot(epochs_x, [h["train_loss"] for h in history], label="Training Loss")
    plt.plot(epochs_x, [h["val_loss"] for h in history], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Drone LSTM Training Curve")
    plt.legend()
    plt.tight_layout()
    plot_path = config.LOGS_DIR / "drone_loss_curve.png"
    plt.savefig(plot_path)
    print(f"Loss curve saved to {plot_path}")

    # -------------------- Log to database --------------------
    database.insert_run(
        navigation_mode="drone", duration=float(merged["timestamp"].max() - merged["timestamp"].min()),
        model="EKF+LSTM", gps_dropout_duration=float(test_df["gps_dropout_duration"].max()),
        noise_level=float(test_df["sensor_noise_level"].mean()),
        baseline_rmse=ekf_metrics["rmse"], ml_rmse=lstm_metrics["rmse"],
        improvement_percent=improvement_percent(ekf_metrics["rmse"], lstm_metrics["rmse"]),
        final_drift=lstm_metrics["final_drift"], notes="scripts/train_drone_model.py",
    )
    print("Run logged to database.")


if __name__ == "__main__":
    main()
