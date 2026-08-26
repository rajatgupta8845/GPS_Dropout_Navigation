"""
Ground-navigation residual-correction models.

Model 1 (baseline): RandomForestRegressor predicting [error_x, error_y]
directly from a single timestep's engineered features. Simple, fast,
explainable (see ml/evaluation.py feature_importance).

Model 2: a small PyTorch LSTM that reads a window of SEQUENCE_LENGTH
timesteps and predicts [error_x, error_y] at every timestep in that window
(many-to-many), which is what lets ml/losses.py compute real velocity/
smoothness/drift terms. At deployment/evaluation time only the last
timestep's output is used as "the current correction".

Model 3 (optional): a small Transformer encoder, offered purely for
comparison -- see README.md "Optional Model 3" for why it is not wired
into the GUI.
"""

import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

import config

GROUND_OUTPUT_SIZE = len(config.GROUND_TARGET_COLUMNS)  # error_x, error_y


def build_random_forest(n_estimators: int = 200, max_depth: int = 12) -> RandomForestRegressor:
    """RandomForestRegressor natively supports multi-output (error_x, error_y)."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=config.RANDOM_SEED,
        n_jobs=-1,
    )


class GroundResidualLSTM(nn.Module):
    """Input sequence -> LSTM(64) -> Dropout -> Dense(32) -> Dense(2), applied at every timestep."""

    def __init__(self, input_size: int, hidden_size: int = config.LSTM_HIDDEN_SIZE,
                 dense_hidden: int = config.DENSE_HIDDEN_SIZE, dropout: float = config.LSTM_DROPOUT,
                 output_size: int = GROUND_OUTPUT_SIZE):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.dense1 = nn.Linear(hidden_size, dense_hidden)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(dense_hidden, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lstm_out, _ = self.lstm(x)           # (batch, seq, hidden)
        out = self.dropout(lstm_out)
        out = self.relu(self.dense1(out))
        out = self.dense2(out)               # (batch, seq, output_size)
        return out


class GroundResidualLSTMUncertainty(nn.Module):
    """Same as GroundResidualLSTM but also predicts a log-variance per output (Delta, sigma)."""

    def __init__(self, input_size: int, hidden_size: int = config.LSTM_HIDDEN_SIZE,
                 dense_hidden: int = config.DENSE_HIDDEN_SIZE, dropout: float = config.LSTM_DROPOUT,
                 output_size: int = GROUND_OUTPUT_SIZE):
        super().__init__()
        self.output_size = output_size
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.dense1 = nn.Linear(hidden_size, dense_hidden)
        self.relu = nn.ReLU()
        self.dense2 = nn.Linear(dense_hidden, output_size * 2)  # mean + log_variance

    def forward(self, x: torch.Tensor):
        lstm_out, _ = self.lstm(x)
        out = self.dropout(lstm_out)
        out = self.relu(self.dense1(out))
        out = self.dense2(out)
        mean, log_var = out[..., :self.output_size], out[..., self.output_size:]
        return mean, log_var


class GroundResidualTransformer(nn.Module):
    """Optional Model 3: a small Transformer encoder, kept intentionally tiny for CPU use."""

    def __init__(self, input_size: int, d_model: int = 32, n_heads: int = 4, n_layers: int = 2,
                 output_size: int = GROUND_OUTPUT_SIZE, dropout: float = 0.1):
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
