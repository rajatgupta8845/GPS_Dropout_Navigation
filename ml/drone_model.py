"""
Drone-navigation residual-correction models. Same architecture family as
ml/ground_model.py, but the output is 3D: [error_x, error_y, error_z].
See ml/ground_model.py for the design rationale.
"""

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

import config

DRONE_OUTPUT_SIZE = len(config.DRONE_TARGET_COLUMNS)  # error_x, error_y, error_z


def build_random_forest(n_estimators: int = 200, max_depth: int = 12) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )


class DroneResidualLSTM(nn.Module):
    """Input sequence -> LSTM(64) -> Dropout -> Dense(32) -> Dense(3), applied at every timestep."""

    def __init__(self, input_size: int, hidden_size: int = config.LSTM_HIDDEN_SIZE,
                 dense_hidden: int = config.DENSE_HIDDEN_SIZE, dropout: float = config.LSTM_DROPOUT,
                 output_size: int = DRONE_OUTPUT_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.dense1 = nn.Linear(hidden_size, dense_hidden)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(dense_hidden, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)
        out = self.dropout(lstm_out)
        out = self.relu(self.dense1(out))
        out = self.dense2(out)
        return out


class DroneResidualLSTMUncertainty(nn.Module):
    """Same as DroneResidualLSTM but also predicts a log-variance per output."""

    def __init__(self, input_size: int, hidden_size: int = config.LSTM_HIDDEN_SIZE,
                 dense_hidden: int = config.DENSE_HIDDEN_SIZE, dropout: float = config.LSTM_DROPOUT,
                 output_size: int = DRONE_OUTPUT_SIZE):
        super().__init__()
        self.output_size = output_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.dense1 = nn.Linear(hidden_size, dense_hidden)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(dense_hidden, output_size * 2)

    def forward(self, x: torch.Tensor):
        lstm_out, _ = self.lstm(x)
        out = self.dropout(lstm_out)
        out = self.relu(self.dense1(out))
        out = self.dense2(out)
        mean, log_var = out[..., :self.output_size], out[..., self.output_size:]
        return mean, log_var


class DroneResidualTransformer(nn.Module):
    """Optional Model 3: a small Transformer encoder, kept intentionally tiny for CPU use."""

    def __init__(self, input_size: int, d_model: int = 32, n_heads: int = 4, n_layers: int = 2,
                 output_size: int = DRONE_OUTPUT_SIZE, dropout: float = 0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.output_head = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.encoder(h)
        return self.output_head(h)
