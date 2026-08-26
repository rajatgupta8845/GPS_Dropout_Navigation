"""
Turns the engineered feature table (ml/feature_engineering.py) into the
arrays models actually train on: flat (timestep, features) arrays for the
Random Forest baseline, and (sample, sequence_length, features) windows for
the LSTM/Transformer models.

Splitting is done by run_id, never by row (see config.TRAIN_RUN_FRACTION /
VAL_RUN_FRACTION / TEST_RUN_FRACTION) so that neighboring, nearly-identical
timesteps from the same simulated trip cannot leak between train and test,
which is the mistake requirement #18 in the project brief warns against.
"""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

import config


def split_runs(run_ids, seed: int = config.RANDOM_SEED):
    """Randomly assign whole runs (not rows) to train/val/test."""
    rng = np.random.default_rng(seed)
    unique_runs = np.array(sorted(set(run_ids)))
    rng.shuffle(unique_runs)

    n = len(unique_runs)
    n_train = max(1, int(n * config.TRAIN_RUN_FRACTION))
    n_val = max(1, int(n * config.VAL_RUN_FRACTION))
    n_train = min(n_train, n - 2) if n > 2 else n_train

    train_runs = set(unique_runs[:n_train].tolist())
    val_runs = set(unique_runs[n_train:n_train + n_val].tolist())
    test_runs = set(unique_runs[n_train + n_val:].tolist())
    return train_runs, val_runs, test_runs


def train_val_test_split_by_run(feature_df: pd.DataFrame, seed: int = config.RANDOM_SEED):
    """Split an engineered feature table into (train_df, val_df, test_df) by run_id."""
    train_runs, val_runs, test_runs = split_runs(feature_df["run_id"].unique(), seed)
    train_df = feature_df[feature_df["run_id"].isin(train_runs)].reset_index(drop=True)
    val_df = feature_df[feature_df["run_id"].isin(val_runs)].reset_index(drop=True)
    test_df = feature_df[feature_df["run_id"].isin(test_runs)].reset_index(drop=True)
    return train_df, val_df, test_df


def make_flat_arrays(df: pd.DataFrame, feature_cols: list[str], target_cols: list[str]):
    """Single-timestep (feature, target) arrays -- what the Random Forest baseline trains on."""
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_cols].to_numpy(dtype=float)
    return X, y


def make_sequences(df: pd.DataFrame, feature_cols: list[str], target_cols: list[str],
                    sequence_length: int = config.SEQUENCE_LENGTH):
    """
    Build sliding-window sequences of shape (samples, sequence_length, n_features).
    The target y has shape (samples, sequence_length, n_targets) -- i.e. the
    residual at EVERY timestep of the window, not just the last one. Training
    on the full window (ml/ground_model.py / ml/drone_model.py use a
    many-to-many LSTM) is what lets ml/losses.py compute genuine velocity,
    smoothness and drift terms from real temporal structure instead of an
    single isolated label. At inference/deployment time only the last
    timestep of the prediction is used as "the current correction".
    Windows never cross a run_id boundary.
    """
    X_list, y_list, run_id_list, timestamp_list = [], [], [], []

    for run_id, run_df in df.groupby("run_id", sort=False):
        run_df = run_df.reset_index(drop=True)
        feats = run_df[feature_cols].to_numpy(dtype=float)
        targets = run_df[target_cols].to_numpy(dtype=float)
        n = len(run_df)
        for end in range(sequence_length, n + 1):
            start = end - sequence_length
            X_list.append(feats[start:end])
            y_list.append(targets[start:end])
            run_id_list.append(run_id)
            timestamp_list.append(run_df["timestamp"].iloc[end - 1])

    n_features = len(feature_cols)
    n_targets = len(target_cols)
    X = np.stack(X_list) if X_list else np.empty((0, sequence_length, n_features))
    y = np.stack(y_list) if y_list else np.empty((0, sequence_length, n_targets))
    meta = pd.DataFrame({"run_id": run_id_list, "timestamp": timestamp_list})
    return X, y, meta


def fit_sequence_scaler(X_train: np.ndarray):
    """Fit a per-feature mean/std scaler on training sequences only."""
    flat = X_train.reshape(-1, X_train.shape[-1])
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    std[std < 1e-8] = 1.0
    return {"mean": mean, "std": std}


def apply_sequence_scaler(X: np.ndarray, scaler: dict) -> np.ndarray:
    return (X - scaler["mean"]) / scaler["std"]


class SequenceDataset(Dataset):
    """Thin PyTorch Dataset wrapper around pre-built (X, y) sequence arrays."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
