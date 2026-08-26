"""
Turns raw filter/model uncertainty numbers into a human-readable confidence
score for the GUI. This is a heuristic, not a rigorously calibrated
probability -- see README.md "Uncertainty-Aware Loss" section for the
disclaimer that must be shown next to any confidence value in the UI.
"""

import numpy as np

# Position error (meters) beyond which we report ~0% confidence
MAX_UNCERTAINTY_METERS = 25.0


def uncertainty_to_confidence(uncertainty_meters: float) -> float:
    """Map a 1-sigma position uncertainty (meters) to a 0-100% confidence score."""
    uncertainty_meters = max(0.0, float(uncertainty_meters))
    ratio = min(1.0, uncertainty_meters / MAX_UNCERTAINTY_METERS)
    confidence = 100.0 * (1.0 - ratio)
    return round(confidence, 1)


def gaussian_nll_to_sigma(log_variance: np.ndarray) -> np.ndarray:
    """Convert a model's predicted log-variance output into a sigma (meters)."""
    variance = np.exp(np.asarray(log_variance))
    return np.sqrt(variance)


def combined_confidence(ekf_uncertainty: float, gps_dropout_duration: float,
                         model_sigma: float = None) -> float:
    """
    Blend EKF covariance, time-since-last-GPS-fix, and (if available) the
    ML model's own predicted sigma into a single confidence percentage.
    """
    base = uncertainty_to_confidence(ekf_uncertainty)
    dropout_penalty = min(40.0, gps_dropout_duration * 0.8)
    confidence = base - dropout_penalty
    if model_sigma is not None:
        model_confidence = uncertainty_to_confidence(model_sigma)
        confidence = 0.5 * confidence + 0.5 * model_confidence
    return round(max(0.0, min(100.0, confidence)), 1)
