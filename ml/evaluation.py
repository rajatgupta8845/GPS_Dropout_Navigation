"""
Metrics for comparing dead reckoning, EKF, and ML-corrected trajectories.

Every function here takes real arrays and computes real numbers -- nothing
is hard-coded. ml/evaluation.py is the ONLY place "final" numbers shown in
the GUI or printed by the training scripts should come from, so that the
project's scientific-integrity requirement (never fake accuracy, never
hard-code improvements) is easy to audit: grep for these function calls.
"""

import numpy as np
import pandas as pd


def _errors(pred_x, true_x, pred_y, true_y, pred_z=None, true_z=None):
    if pred_z is not None:
        return np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2 + (pred_z - true_z) ** 2)
    return np.sqrt((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2)


def compute_position_metrics(pred_x, true_x, pred_y, true_y, pred_z=None, true_z=None,
                              timestamps=None) -> dict:
    """Core error metrics shared by ground (2D) and drone (2D/3D) evaluation."""
    pred_x, true_x, pred_y, true_y = map(np.asarray, (pred_x, true_x, pred_y, true_y))
    if pred_z is not None:
        pred_z, true_z = np.asarray(pred_z), np.asarray(true_z)
    errors = np.asarray(_errors(pred_x, true_x, pred_y, true_y, pred_z, true_z))

    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(errors))
    median = float(np.median(errors))
    p95 = float(np.percentile(errors, 95))
    final_drift = float(errors[-1]) if len(errors) else float("nan")

    if timestamps is not None and len(timestamps) > 1:
        duration = timestamps[-1] - timestamps[0]
        drift_per_second = final_drift / duration if duration > 0 else float("nan")
    else:
        drift_per_second = float("nan")

    distance_traveled = float(np.sum(np.hypot(np.diff(true_x), np.diff(true_y))))
    drift_per_100m = final_drift / (distance_traveled / 100.0) if distance_traveled > 0 else float("nan")

    return {
        "rmse": rmse,
        "mae": mae,
        "median_error": median,
        "p95_error": p95,
        "final_drift": final_drift,
        "drift_per_second": drift_per_second,
        "drift_per_100m": drift_per_100m,
    }


def compute_heading_error(pred_heading, true_heading) -> dict:
    """Mean absolute circular heading error, in degrees."""
    pred_heading, true_heading = np.asarray(pred_heading), np.asarray(true_heading)
    diff = np.mod(pred_heading - true_heading + np.pi, 2 * np.pi) - np.pi
    return {
        "heading_error_deg_mean": float(np.degrees(np.mean(np.abs(diff)))),
        "heading_error_deg_p95": float(np.degrees(np.percentile(np.abs(diff), 95))),
    }


def compute_recovery_error(errors: np.ndarray, gps_available: np.ndarray, steps_after: int = 5) -> float:
    """
    Mean position error in the first `steps_after` samples right after GPS
    comes back from an outage -- measures how quickly the estimate snaps
    back to the truth once GPS is restored.
    """
    errors = np.asarray(errors)
    gps_available = np.asarray(gps_available).astype(bool)
    recovery_errors = []
    for i in range(1, len(gps_available)):
        if gps_available[i] and not gps_available[i - 1]:
            window = errors[i:i + steps_after]
            if len(window):
                recovery_errors.append(np.mean(window))
    return float(np.mean(recovery_errors)) if recovery_errors else float("nan")


def compute_velocity_error(pred_vx, true_vx, pred_vy, true_vy, pred_vz=None, true_vz=None) -> float:
    if pred_vz is not None:
        err = np.sqrt((pred_vx - true_vx) ** 2 + (pred_vy - true_vy) ** 2 + (pred_vz - true_vz) ** 2)
    else:
        err = np.sqrt((pred_vx - true_vx) ** 2 + (pred_vy - true_vy) ** 2)
    return float(np.mean(err))


def improvement_percent(baseline_rmse: float, corrected_rmse: float) -> float:
    if baseline_rmse == 0:
        return 0.0
    return round((baseline_rmse - corrected_rmse) / baseline_rmse * 100.0, 2)


def compare_methods(methods: dict[str, dict]) -> pd.DataFrame:
    """
    methods: {"Dead Reckoning": {...metrics...}, "EKF": {...}, "EKF + RF": {...}, ...}
    Returns a tidy comparison DataFrame, ready to print or plot.
    """
    rows = []
    for name, metrics in methods.items():
        row = {"method": name}
        row.update(metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def feature_importance(rf_model, feature_names: list[str]) -> pd.Series:
    """RandomForest feature importances, sorted descending -- for explainability."""
    importances = pd.Series(rf_model.feature_importances_, index=feature_names)
    return importances.sort_values(ascending=False)
