"""Tests for feature engineering, sequence building, and train/val/test splitting."""

import numpy as np
import pandas as pd

import config
from simulation.ground_simulator import generate_ground_dataset
from simulation.drone_simulator import generate_drone_dataset
from ml.feature_engineering import build_ground_features, build_drone_features
from ml.datasets import (train_val_test_split_by_run, make_flat_arrays, make_sequences,
                          fit_sequence_scaler, apply_sequence_scaler, split_runs)


def test_ground_features_have_no_missing_values():
    raw = generate_ground_dataset(n_rows=1200, num_runs=4, seed=1)
    feat = build_ground_features(raw)
    assert feat[config.GROUND_ENGINEERED_FEATURE_COLUMNS].isna().sum().sum() == 0


def test_ground_features_contain_all_engineered_columns():
    raw = generate_ground_dataset(n_rows=1000, num_runs=3, seed=1)
    feat = build_ground_features(raw)
    for col in config.GROUND_ENGINEERED_FEATURE_COLUMNS + config.GROUND_TARGET_COLUMNS:
        assert col in feat.columns


def test_drone_features_have_no_missing_values():
    raw = generate_drone_dataset(n_rows=1200, num_runs=4, seed=2)
    feat = build_drone_features(raw)
    assert feat[config.DRONE_ENGINEERED_FEATURE_COLUMNS].isna().sum().sum() == 0


def test_split_runs_is_disjoint_and_covers_all_runs():
    run_ids = list(range(20))
    train, val, test = split_runs(run_ids, seed=42)
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)
    assert train | val | test == set(run_ids)


def test_train_val_test_split_by_run_no_row_leakage():
    raw = generate_ground_dataset(n_rows=2000, num_runs=10, seed=3)
    feat = build_ground_features(raw)
    train_df, val_df, test_df = train_val_test_split_by_run(feat)
    train_runs = set(train_df["run_id"].unique())
    val_runs = set(val_df["run_id"].unique())
    test_runs = set(test_df["run_id"].unique())
    assert train_runs.isdisjoint(val_runs)
    assert train_runs.isdisjoint(test_runs)
    assert val_runs.isdisjoint(test_runs)


def test_make_flat_arrays_shapes():
    raw = generate_ground_dataset(n_rows=800, num_runs=3, seed=4)
    feat = build_ground_features(raw)
    X, y = make_flat_arrays(feat, config.GROUND_ENGINEERED_FEATURE_COLUMNS, config.GROUND_TARGET_COLUMNS)
    assert X.shape == (len(feat), len(config.GROUND_ENGINEERED_FEATURE_COLUMNS))
    assert y.shape == (len(feat), len(config.GROUND_TARGET_COLUMNS))


def test_make_sequences_shapes_and_no_cross_run_windows():
    raw = generate_ground_dataset(n_rows=1500, num_runs=5, seed=5)
    feat = build_ground_features(raw)
    seq_len = 10
    X, y, meta = make_sequences(feat, config.GROUND_ENGINEERED_FEATURE_COLUMNS,
                                 config.GROUND_TARGET_COLUMNS, sequence_length=seq_len)
    assert X.shape[1] == seq_len
    assert X.shape[2] == len(config.GROUND_ENGINEERED_FEATURE_COLUMNS)
    assert y.shape[0] == X.shape[0]
    assert len(meta) == X.shape[0]

    # every window's sample count for a run must not exceed that run's row count
    for run_id, run_meta in meta.groupby("run_id"):
        run_len = (feat["run_id"] == run_id).sum()
        assert len(run_meta) == max(0, run_len - seq_len + 1)


def test_sequence_scaler_normalizes_to_unit_std():
    raw = generate_ground_dataset(n_rows=1000, num_runs=3, seed=6)
    feat = build_ground_features(raw)
    X, y, _ = make_sequences(feat, config.GROUND_ENGINEERED_FEATURE_COLUMNS, config.GROUND_TARGET_COLUMNS,
                              sequence_length=10)
    scaler = fit_sequence_scaler(X)
    X_scaled = apply_sequence_scaler(X, scaler)
    flat = X_scaled.reshape(-1, X_scaled.shape[-1])
    assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(flat.std(axis=0), 1.0, atol=1e-6)
