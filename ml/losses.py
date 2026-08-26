"""
Composite navigation loss for the residual-correction models.

Plain MSE on the final-timestep residual is the starting point, but this
project's models predict a residual at EVERY timestep of the input window
(see ml/datasets.py make_sequences and ml/ground_model.py / ml/drone_model.py),
so we get genuine temporal structure to build extra loss terms from -- no
term here is faked or duplicated math dressed up with a new name:

  position loss     MSE(pred, true) at every timestep -- the core signal.
  velocity loss      MSE between the predicted correction's rate of change
                      and the true correction's rate of change (finite
                      difference over real elapsed time, delta_time).
  smoothness loss     penalizes a large second derivative of the PREDICTED
                      correction alone (no label needed) -- discourages a
                      jittery, physically implausible correction signal.
  drift loss          compares total drift accumulated across the window
                      (last timestep minus first timestep) between the
                      prediction and the truth -- directly targets the
                      thing we actually care about (does the correction
                      keep up with growing dead-reckoning drift?).
  altitude loss (drone only) extra weight on the z residual, since vertical
                      error matters differently than horizontal error.
"""

import torch
import torch.nn as nn

import config


def position_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred - target) ** 2)


def velocity_consistency_loss(pred: torch.Tensor, target: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
    dt_safe = dt[:, 1:].clamp(min=1e-3).unsqueeze(-1)
    pred_vel = (pred[:, 1:, :] - pred[:, :-1, :]) / dt_safe
    true_vel = (target[:, 1:, :] - target[:, :-1, :]) / dt_safe
    return torch.mean((pred_vel - true_vel) ** 2)


def smoothness_loss(pred: torch.Tensor) -> torch.Tensor:
    first_diff = pred[:, 1:, :] - pred[:, :-1, :]
    second_diff = first_diff[:, 1:, :] - first_diff[:, :-1, :]
    return torch.mean(second_diff ** 2)


def drift_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred_drift = pred[:, -1, :] - pred[:, 0, :]
    true_drift = target[:, -1, :] - target[:, 0, :]
    return torch.mean((pred_drift - true_drift) ** 2)


def altitude_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return torch.mean((pred[..., 2] - target[..., 2]) ** 2)


class NavigationLoss(nn.Module):
    """Total = position + w_vel*velocity + w_smooth*smoothness + w_drift*drift (+ w_alt*altitude)."""

    def __init__(self, is_drone: bool = False, weights: dict | None = None):
        super().__init__()
        w = weights or config.LOSS_WEIGHTS
        self.w_vel = w["velocity"]
        self.w_smooth = w["smoothness"]
        self.w_drift = w["drift"]
        self.w_alt = w.get("altitude", 0.0)
        self.is_drone = is_drone

    def forward(self, pred: torch.Tensor, target: torch.Tensor, dt: torch.Tensor):
        pos = position_loss(pred, target)
        vel = velocity_consistency_loss(pred, target, dt)
        smooth = smoothness_loss(pred)
        drift = drift_loss(pred, target)

        total = pos + self.w_vel * vel + self.w_smooth * smooth + self.w_drift * drift
        components = {
            "position": pos.item(),
            "velocity": vel.item(),
            "smoothness": smooth.item(),
            "drift": drift.item(),
        }
        if self.is_drone:
            alt = altitude_loss(pred, target)
            total = total + self.w_alt * alt
            components["altitude"] = alt.item()

        return total, components


def gaussian_nll_loss(pred_mean: torch.Tensor, log_variance: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Optional uncertainty-aware loss: error^2 / variance + log(variance)."""
    variance = torch.exp(log_variance).clamp(min=1e-6)
    return torch.mean((pred_mean - target) ** 2 / variance + log_variance)
