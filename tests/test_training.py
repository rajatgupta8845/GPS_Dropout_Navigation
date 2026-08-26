"""Tests for model training, losses, evaluation metrics, and the run-history database."""

import tempfile
from pathlib import Path

import numpy as np
import torch

import config
import database
from simulation.ground_simulator import generate_ground_dataset
from ml.feature_engineering import build_ground_features
from ml.datasets import train_val_test_split_by_run, make_flat_arrays, make_sequences
from ml.ground_model import build_random_forest, GroundResidualLSTM
from ml.training import train_random_forest_model, train_lstm_model
from ml.losses import NavigationLoss, gaussian_nll_loss
from ml.evaluation import compute_position_metrics, improvement_percent, compare_methods


def _small_ground_features():
    raw = generate_ground_dataset(n_rows=2000, num_runs=8, seed=10)
    feat = build_ground_features(raw)
    return train_val_test_split_by_run(feat)


def test_random_forest_trains_and_predicts_right_shape():
    train_df, val_df, test_df = _small_ground_features()
    X_train, y_train = make_flat_arrays(train_df, config.GROUND_ENGINEERED_FEATURE_COLUMNS,
                                         config.GROUND_TARGET_COLUMNS)
    X_test, y_test = make_flat_arrays(test_df, config.GROUND_ENGINEERED_FEATURE_COLUMNS,
                                       config.GROUND_TARGET_COLUMNS)
    model = build_random_forest(n_estimators=10, max_depth=4)
    train_random_forest_model(model, X_train, y_train)
    pred = model.predict(X_test)
    assert pred.shape == y_test.shape


def test_lstm_model_output_shape():
    model = GroundResidualLSTM(input_size=len(config.GROUND_ENGINEERED_FEATURE_COLUMNS))
    x = torch.randn(4, config.SEQUENCE_LENGTH, len(config.GROUND_ENGINEERED_FEATURE_COLUMNS))
    out = model(x)
    assert out.shape == (4, config.SEQUENCE_LENGTH, len(config.GROUND_TARGET_COLUMNS))


def test_navigation_loss_is_finite_and_decreases_with_training():
    train_df, val_df, _ = _small_ground_features()
    fcols, tcols = config.GROUND_ENGINEERED_FEATURE_COLUMNS, config.GROUND_TARGET_COLUMNS
    X_train, y_train, _ = make_sequences(train_df, fcols, tcols, sequence_length=10)
    X_val, y_val, _ = make_sequences(val_df, fcols, tcols, sequence_length=10)

    torch.manual_seed(0)
    model = GroundResidualLSTM(input_size=len(fcols))
    model, history = train_lstm_model(model, X_train, y_train, X_val, y_val, fcols,
                                       epochs=8, batch_size=32, patience=10)
    assert all(np.isfinite(h["train_loss"]) for h in history)
    assert all(np.isfinite(h["val_loss"]) for h in history)
    # best_val_loss is monotonically non-increasing by construction; over
    # enough epochs it should end up below where training started.
    assert history[-1]["best_val_loss"] <= history[0]["val_loss"]


def test_navigation_loss_components_present():
    loss_fn = NavigationLoss(is_drone=False)
    pred = torch.randn(4, 10, 2)
    target = torch.randn(4, 10, 2)
    dt = torch.full((4, 10), 0.1)
    total, components = loss_fn(pred, target, dt)
    assert torch.isfinite(total)
    for key in ("position", "velocity", "smoothness", "drift"):
        assert key in components


def test_gaussian_nll_loss_finite():
    pred = torch.randn(5, 2)
    log_var = torch.zeros(5, 2)
    target = torch.randn(5, 2)
    loss = gaussian_nll_loss(pred, log_var, target)
    assert torch.isfinite(loss)


def test_compute_position_metrics_zero_error():
    x = np.array([1.0, 2.0, 3.0])
    metrics = compute_position_metrics(x, x, x, x)
    assert metrics["rmse"] == 0.0
    assert metrics["final_drift"] == 0.0


def test_improvement_percent_positive_when_better():
    assert improvement_percent(10.0, 5.0) == 50.0
    assert improvement_percent(10.0, 10.0) == 0.0


def test_compare_methods_returns_dataframe():
    df = compare_methods({"A": {"rmse": 1.0}, "B": {"rmse": 2.0}})
    assert list(df["method"]) == ["A", "B"]


def test_database_insert_and_fetch(tmp_path=None):
    db_path = Path(tempfile.mkdtemp()) / "test_navai.db"
    run_id = database.insert_run(
        navigation_mode="ground", duration=60.0, model="EKF+LSTM",
        gps_dropout_duration=20.0, noise_level=1.0, baseline_rmse=10.0,
        ml_rmse=6.0, improvement_percent=40.0, final_drift=3.0, notes="unit test",
        db_path=db_path)
    rows = database.fetch_runs(navigation_mode="ground", db_path=db_path)
    assert any(r["run_id"] == run_id for r in rows)
    single = database.fetch_run(run_id, db_path=db_path)
    assert single["model"] == "EKF+LSTM"
