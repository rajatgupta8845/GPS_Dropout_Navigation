"""
Training routines for both residual-correction models.

Implements the "legitimate training techniques" required by the project
brief: Adam optimizer, learning-rate scheduling (ReduceLROnPlateau),
gradient clipping, L2 weight decay (in the optimizer), dropout (in the
model), early stopping with best-checkpoint saving, optional Gaussian noise
augmentation, and simple curriculum learning (train on the easiest
scenarios first, then progressively add harder ones).

Nothing here manipulates the reported metrics -- ml/evaluation.py always
recomputes them from scratch on held-out data.
"""

import time

import numpy as np
import torch
from torch.utils.data import DataLoader

import config
from ml.datasets import SequenceDataset
from ml.losses import NavigationLoss


def train_random_forest_model(model, X_train: np.ndarray, y_train: np.ndarray):
    """Fit the RandomForest baseline. Returns the fitted model."""
    model.fit(X_train, y_train)
    return model


def _run_epoch(model, loader, loss_fn, dt_idx, optimizer=None, noise_std: float = 0.0):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss, n_batches = 0.0, 0
    with torch.set_grad_enabled(is_training):
        for X_batch, y_batch in loader:
            if is_training and noise_std > 0:
                X_batch = X_batch + torch.randn_like(X_batch) * noise_std

            dt_batch = X_batch[:, :, dt_idx]
            pred = model(X_batch)
            loss, _components = loss_fn(pred, y_batch, dt_batch)

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(1, n_batches)


def train_lstm_model(model, X_train, y_train, X_val, y_val, feature_cols: list[str],
                      is_drone: bool = False, epochs: int = config.EPOCHS,
                      lr: float = config.LEARNING_RATE, batch_size: int = config.BATCH_SIZE,
                      weight_decay: float = config.WEIGHT_DECAY,
                      patience: int = config.EARLY_STOPPING_PATIENCE,
                      noise_std: float = 0.02, checkpoint_path=None, progress_callback=None):
    """
    Train an LSTM residual model with early stopping + best-checkpoint saving.

    progress_callback(epoch, train_loss, val_loss, best_val_loss, lr, patience_counter)
    is called after every epoch so the GUI training panel can display live
    progress without freezing (call this from a worker thread).

    Returns (model, history) where history is a list of per-epoch dicts.
    """
    dt_idx = feature_cols.index("delta_time")

    train_loader = DataLoader(SequenceDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(SequenceDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    loss_fn = NavigationLoss(is_drone=is_drone)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best_val_loss = float("inf")
    patience_counter = 0
    history = []
    best_state = None

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = _run_epoch(model, train_loader, loss_fn, dt_idx, optimizer=optimizer, noise_std=noise_std)
        val_loss = _run_epoch(model, val_loader, loss_fn, dt_idx, optimizer=None, noise_std=0.0)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        improved = val_loss < best_val_loss - 1e-6
        if improved:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if checkpoint_path is not None:
                torch.save(best_state, checkpoint_path)
        else:
            patience_counter += 1

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "lr": current_lr,
            "patience_counter": patience_counter,
            "seconds": time.time() - start,
        }
        history.append(record)
        print(f"Epoch {epoch:02d}  Train Loss: {train_loss:.4f}  Val Loss: {val_loss:.4f}  "
              f"Best: {best_val_loss:.4f}  LR: {current_lr:.6f}")

        if progress_callback is not None:
            progress_callback(**record)

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    print("Best model saved.")
    return model, history


def curriculum_scenario_order() -> list[str]:
    """
    Easiest-to-hardest scenario ordering used for curriculum learning:
    short outages / low noise first, then progressively harder conditions.
    """
    return [
        "scenario_1_clean",
        "scenario_2_mild_noise",
        "scenario_5_magnetic_interference",
        "scenario_3_gps_outage",
        "scenario_4_heavy_vibration",
        "scenario_6_multi_degradation",
    ]


def build_curriculum_stages(train_df, min_scenarios: int = 2):
    """
    Split a training dataframe into progressively harder curriculum stages.
    Stage i includes all scenarios up to and including position i in
    curriculum_scenario_order(), so the model first learns from easy runs
    before longer outages / heavier noise are introduced.
    """
    order = curriculum_scenario_order()
    available = [s for s in order if s in set(train_df["scenario"].unique())]
    if len(available) < min_scenarios:
        return [train_df]

    stages = []
    for i in range(min_scenarios, len(available) + 1):
        allowed = set(available[:i])
        stages.append(train_df[train_df["scenario"].isin(allowed)].reset_index(drop=True))
    return stages
