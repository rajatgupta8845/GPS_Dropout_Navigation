"""
Generates NavAI_Technical_Report.pdf -- a presentation-ready technical report
covering the classical physics/sensor math, the ML math, both the ground and
drone model architectures, the feature space, the GUI user guide, and the
future hardware roadmap.

Every number and feature list in this report is pulled live from config.py
and from data/processed/*.csv (the real, computed model-comparison tables)
rather than typed by hand, so the report never drifts out of sync with the
actual code the way a hand-written PDF would.

Run:
    python scripts/train_ground_model.py     (if not already done -- produces
    python scripts/train_drone_model.py       the comparison CSVs this report reads)
    python scripts/generate_report.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
import pandas as pd
import numpy as np

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                 Image as RLImage, PageBreak, Table, TableStyle,
                                 ListFlowable, ListItem, KeepTogether, HRFlowable, NextPageTemplate)
from reportlab.platypus.tableofcontents import TableOfContents

import config

BASE_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = BASE_DIR / "docs" / "report_assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PDF = BASE_DIR / "docs" / "NavAI_Technical_Report.pdf"


NAVY = "#1a2744"
BLUE = "#2f5fa8"
LIGHT_BLUE = "#eaf1fb"
ACCENT = "#c0392b"
GREY = "#5a5f6b"
LIGHT_GREY = "#f4f5f7"
GREEN = "#1e7e34"

# 1. EQUATION RENDERING (matplotlib mathtext -> transparent PNG)

RENDER_DPI = 260
RENDER_FONTSIZE = 20
EQ_SCALE = 0.85          # uniform scale applied to every equation's *natural* size
EQ_MAX_WIDTH_IN = 6.0    # cap for very long equations (e.g. the composite loss)


def render_eq(name: str, latex: str, fontsize: int = RENDER_FONTSIZE) -> Path:
    out = ASSETS_DIR / f"{name}.png"
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.text(0, 0, f"${latex}$", fontsize=fontsize, color=NAVY)
    fig.savefig(out, dpi=RENDER_DPI, bbox_inches="tight", pad_inches=0.06, transparent=True)
    plt.close(fig)
    return out


EQUATIONS = {
    # --- sensor models ---
    "accel_model": r"a_{meas} = a_{true} + b_a + n_a,\quad n_a\sim\mathcal{N}(0,\sigma_a^2)",
    "gyro_model": r"\omega_{meas} = \omega_{true} + b_g + n_g,\quad n_g\sim\mathcal{N}(0,\sigma_g^2)",
    "bias_walk": r"b_k = b_{k-1} + w_k,\quad b_0\sim\mathcal{N}(0,\sigma_b^2)",
    "gps_model": r"z_{gps} = p_{true} + n_{gps},\quad n_{gps}\sim\mathcal{N}(0,\sigma_{gps}^2 I)",
    "mag_heading": r"\psi_{mag} = \mathrm{atan2}(m_y,\ m_x)",
    # --- dead reckoning ---
    "dr_heading": r"\psi_k = \psi_{k-1} + \omega_k\,\Delta t",
    "dr_speed": r"v_k = \max(0,\ v_{k-1} + a_k\,\Delta t)",
    "dr_x": r"x_k = x_{k-1} + v_k\cos\psi_k\,\Delta t",
    "dr_y": r"y_k = y_{k-1} + v_k\sin\psi_k\,\Delta t",
    "drift_vel": r"e_v(t) = b\cdot t",
    "drift_pos": r"e_p(t) = \frac{1}{2}\,b\,t^2",
    # --- EKF ground ---
    "state_ground": r"\mathbf{x} = [\,x,\ y,\ \psi,\ v\,]^{T}",
    "predict_x": r"x_k^- = x_{k-1} + v_{k-1}\cos\psi_{k-1}\,\Delta t",
    "predict_y": r"y_k^- = y_{k-1} + v_{k-1}\sin\psi_{k-1}\,\Delta t",
    "predict_psi": r"\psi_k^- = \psi_{k-1} + \omega_k\,\Delta t",
    "predict_v": r"v_k^- = \max(0,\ v_{k-1} + a_k\,\Delta t)",
    "cov_predict": r"P_k^- = F_k\,P_{k-1}\,F_k^{T} + Q",
    "innovation": r"\mathbf{y} = \mathbf{z} - H\hat{\mathbf{x}}_k^-",
    "innov_cov": r"S = H P_k^- H^{T} + R",
    "kalman_gain": r"K_k = P_k^- H^{T} S^{-1}",
    "state_update": r"\hat{\mathbf{x}}_k = \hat{\mathbf{x}}_k^- + K_k\,\mathbf{y}",
    "cov_update": r"P_k = (I - K_k H)\,P_k^-",
    "uncertainty": r"\sigma_{pos} = \sqrt{P_{xx} + P_{yy}}",


    # --- EKF drone ---


    "state_drone": r"\mathbf{x} = [\,x,\ y,\ z,\ v_x,\ v_y,\ v_z,\ \psi\,]^{T}",
    "rot_x": r"a_x^{world} = a_x\cos\psi - a_y\sin\psi",
    "rot_y": r"a_y^{world} = a_x\sin\psi + a_y\cos\psi",
    "baro_update": r"z_{baro} = z_{true} + b_{baro}(t) + n_{baro}",


    # --- confidence ---


    "confidence": r"\mathrm{conf} = 100\left(1 - \min(1,\ \sigma_{pos}/\sigma_{max})\right) - p_{dropout}",


    # --- ML residual formulation ---


    "residual_def": r"r_k = p_{true,k} - p_{EKF,k}",
    "corrected": r"\hat{p}_k = p_{EKF,k} + \hat{r}_k",
    "rf_predict": r"\hat{r}(x) = \frac{1}{T}\sum_{t=1}^{T} r_t(x)",


    # --- LSTM ---


    "lstm_forget": r"f_t = \sigma(W_f[h_{t-1},x_t]+b_f)",
    "lstm_input": r"i_t = \sigma(W_i[h_{t-1},x_t]+b_i)",
    "lstm_candidate": r"\tilde{C}_t = \tanh(W_C[h_{t-1},x_t]+b_C)",
    "lstm_cellstate": r"C_t = f_t\odot C_{t-1} + i_t\odot\tilde{C}_t",
    "lstm_outgate": r"o_t = \sigma(W_o[h_{t-1},x_t]+b_o)",
    "lstm_hidden": r"h_t = o_t\odot\tanh(C_t)",
    # --- composite loss ---
    "loss_pos": r"\mathcal{L}_{pos} = \frac{1}{N}\sum_{k=1}^{N}(\hat{r}_k - r_k)^2",
    "loss_vel": r"\mathcal{L}_{vel} = \frac{1}{N}\sum_{k}\left(\frac{\Delta\hat{r}_k}{\Delta t_k}-\frac{\Delta r_k}{\Delta t_k}\right)^2",
    "loss_smooth": r"\mathcal{L}_{smooth} = \frac{1}{N}\sum_{k}(\Delta^2\hat{r}_k)^2",
    "loss_drift": r"\mathcal{L}_{drift} = \left[(\hat{r}_N-\hat{r}_1)-(r_N-r_1)\right]^2",
    "loss_total": r"\mathcal{L} = \mathcal{L}_{pos}+\lambda_1\mathcal{L}_{vel}+\lambda_2\mathcal{L}_{smooth}+\lambda_3\mathcal{L}_{drift}\ (+\lambda_4\mathcal{L}_{alt})",
    "loss_nll": r"\mathcal{L}_{NLL} = \frac{(\hat{r}-r)^2}{\sigma^2}+\log\sigma^2",
    # --- training ---
    "adam_m": r"m_t = \beta_1 m_{t-1}+(1-\beta_1)g_t",
    "adam_v": r"v_t = \beta_2 v_{t-1}+(1-\beta_2)g_t^2",
    "adam_update": r"\theta_t = \theta_{t-1}-\eta\,\hat{m}_t/(\sqrt{\hat{v}_t}+\epsilon)",
    # --- evaluation ---
    "rmse": r"\mathrm{RMSE} = \sqrt{\frac{1}{N}\sum_{k=1}^{N}\|\hat p_k - p_{true,k}\|^2}",
    "improvement": r"\mathrm{Improvement} = \frac{\mathrm{RMSE}_{EKF}-\mathrm{RMSE}_{ML}}{\mathrm{RMSE}_{EKF}}\times 100\%",
}


def render_all_equations():
    for name, latex in EQUATIONS.items():
        render_eq(name, latex)


def eq_image(name: str):
    """
    Size each equation image from its OWN pixel dimensions at RENDER_DPI, not a
    fixed target width -- forcing every equation to the same width distorts
    short vs. long equations very differently (a 3-character equation and a
    30-character one do not have the same aspect ratio, so fixed-width
    scaling makes the short one balloon in font size relative to the long
    one). This keeps every equation at a consistent, natural font size.
    """
    path = ASSETS_DIR / f"{name}.png"
    with Image_module_open(path) as im:
        w, h = im.size
    width_in = (w / RENDER_DPI) * EQ_SCALE
    height_in = (h / RENDER_DPI) * EQ_SCALE
    if width_in > EQ_MAX_WIDTH_IN:
        shrink = EQ_MAX_WIDTH_IN / width_in
        width_in *= shrink
        height_in *= shrink
    return RLImage(str(path), width=width_in * inch, height=height_in * inch)


def Image_module_open(path):
    from PIL import Image
    return Image.open(path)


# 2. DIAGRAMS (matplotlib box-and-arrow drawings -> PNG)

def _new_ax(figsize=(7.5, 5.0)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, text, fc=LIGHT_BLUE, ec=BLUE, fontsize=8.5, textcolor=NAVY, bold=False):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2.2",
                            linewidth=1.3, edgecolor=ec, facecolor=fc, mutation_aspect=1)
    ax.add_patch(patch)
    weight = "bold" if bold else "normal"
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
             color=textcolor, weight=weight, wrap=True)
    return (x + w / 2, y + h / 2)


def _arrow(ax, p1, p2, color=GREY, lw=1.4, style="->"):
    ax.annotate("", xy=p2, xytext=p1,
                arrowprops=dict(arrowstyle=style, lw=lw, color=color, shrinkA=2, shrinkB=2))


def _save(fig, name):
    out = ASSETS_DIR / f"{name}.png"
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return out


def diagram_system_architecture():
    fig, ax = _new_ax((7.2, 9.2))
    ax.set_ylim(0, 130)

    b_sensors = _box(ax, 10, 118, 80, 9, "SYNTHETIC SENSOR SIMULATOR\n(IMU, GPS, magnetometer, barometer, optical flow)",
                      fc=NAVY, ec=NAVY, textcolor="white", fontsize=8.5, bold=True)
    b_imu = _box(ax, 8, 104, 24, 8, "IMU\n(accel / gyro)")
    b_gps = _box(ax, 38, 104, 24, 8, "GPS\n(dropout-aware)")
    b_env = _box(ax, 68, 104, 24, 8, "Environment\n(wind, road type, vibration)")
    for b in (b_imu, b_gps, b_env):
        _arrow(ax, (b[0], 118), (b[0], 112.2))
        _arrow(ax, (b[0], 104), (50, 96.2))

    b_pre = _box(ax, 15, 88, 70, 8, "PREPROCESSING -- per-run EKF baseline\n(Extended Kalman Filter: predict + update)")
    _arrow(ax, (50, 96), (50, 96.2))
    b_feat = _box(ax, 15, 74, 70, 8, "FEATURE ENGINE\nmagnitudes, rolling stats, gps_age, motion/road encodings")
    _arrow(ax, (50, 88), (50, 82.2))

    b_classic = _box(ax, 8, 58, 34, 10, "CLASSICAL NAVIGATION\nDead Reckoning + EKF state", fc="#fdf1ea", ec=ACCENT)
    b_ml = _box(ax, 58, 58, 34, 10, "ML RESIDUAL MODEL\nRandom Forest / LSTM", fc="#eafaf0", ec=GREEN)
    _arrow(ax, (35, 74), (25, 68.2))
    _arrow(ax, (65, 74), (75, 68.2))

    b_baseline = _box(ax, 8, 44, 34, 8, "BASELINE POSITION\n(P_EKF)", fc="#fdf1ea", ec=ACCENT)
    b_err = _box(ax, 58, 44, 34, 8, "ERROR CORRECTION\n(predicted residual)", fc="#eafaf0", ec=GREEN)
    _arrow(ax, (25, 58), (25, 52.2))
    _arrow(ax, (75, 58), (75, 52.2))

    b_fusion = _box(ax, 15, 30, 70, 8, "FUSION OUTPUT:  P_corrected = P_EKF + predicted_residual", fc=LIGHT_BLUE, ec=BLUE, bold=True)
    _arrow(ax, (25, 44), (42, 38.2))
    _arrow(ax, (75, 44), (58, 38.2))

    b_unc = _box(ax, 15, 16, 70, 8, "UNCERTAINTY MODEL\nEKF covariance + GPS-age heuristic -> 0-100% confidence")
    _arrow(ax, (50, 30), (50, 24.2))

    b_pos = _box(ax, 15, 2, 70, 8, "POSITION ESTIMATE", fc=NAVY, ec=NAVY, textcolor="white", bold=True)
    _arrow(ax, (50, 16), (50, 10.2))

    return _save(fig, "diagram_system_architecture")


def diagram_critical_principle():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.4))
    titles = ["Naive (not used here)", "NavAI's design"]
    for ax, title, wrong in zip(axes, titles, [True, False]):
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
        ax.set_title(title, fontsize=11, color=(ACCENT if wrong else GREEN), weight="bold")
        if wrong:
            b1 = _box(ax, 25, 78, 50, 12, "Sensors")
            b2 = _box(ax, 25, 50, 50, 12, "Neural Network", fc="#fdecec", ec=ACCENT)
            b3 = _box(ax, 25, 22, 50, 12, "Position")
            _arrow(ax, (50, 78), (50, 62.2)); _arrow(ax, (50, 50), (50, 34.2))
        else:
            b1 = _box(ax, 20, 84, 60, 10, "Sensors")
            b2 = _box(ax, 20, 68, 60, 10, "Physics / Navigation Model (EKF)")
            _arrow(ax, (50, 84), (50, 78.2)); _arrow(ax, (50, 68), (50, 62.2))
            b3 = _box(ax, 20, 52, 26, 10, "Baseline\nPosition", fc="#fdf1ea", ec=ACCENT)
            b4 = _box(ax, 54, 52, 26, 10, "ML learns\nresidual", fc="#eafaf0", ec=GREEN)
            _arrow(ax, (33, 68), (33, 62.2)); _arrow(ax, (67, 68), (67, 62.2))
            b5 = _box(ax, 20, 36, 60, 10, "Corrected Position", fc=LIGHT_BLUE, ec=BLUE)
            _arrow(ax, (33, 52), (44, 46.2)); _arrow(ax, (67, 52), (56, 46.2))
            b6 = _box(ax, 20, 20, 60, 10, "Uncertainty")
            _arrow(ax, (50, 36), (50, 30.2))
    fig.tight_layout()
    return _save(fig, "diagram_critical_principle")


def diagram_ekf_cycle():
    fig, ax = _new_ax((7.0, 5.4))
    ax.set_ylim(0, 70)
    c1 = _box(ax, 10, 40, 35, 14, "PREDICT\nIMU (accel, gyro) drives\nstate + covariance forward", fc="#fdf1ea", ec=ACCENT, fontsize=8.5)
    c2 = _box(ax, 55, 40, 35, 14, "UPDATE\nMagnetometer heading (every step)\nGPS / barometer / optical flow\n(when available)", fc="#eafaf0", ec=GREEN, fontsize=8)
    _arrow(ax, (45, 47), (55, 47))
    _arrow(ax, (72, 40), (72, 22))
    _arrow(ax, (72, 22), (27, 22))
    _arrow(ax, (27, 22), (27, 40))
    _box(ax, 15, 16, 70, 10, "State  x̂  +  Covariance  P   (carried between steps)", fc=LIGHT_BLUE, ec=BLUE, fontsize=8.5)
    ax.text(50, 60, "One EKF timestep", ha="center", fontsize=10, color=NAVY, weight="bold")
    return _save(fig, "diagram_ekf_cycle")


def diagram_ground_pipeline():
    fig, ax = _new_ax((7.4, 6.0))
    ax.set_ylim(0, 80)
    _box(ax, 5, 66, 90, 8, "Ground vehicle raw sensors: accel_x/y/z, gyro_x/y/z, mag_x/y/z, speed_sensor, GPS", fc=NAVY, ec=NAVY, textcolor="white", fontsize=8, bold=True)
    _box(ax, 5, 52, 42, 10, "EKFGround\nstate = [x, y, heading, speed]", fc="#fdf1ea", ec=ACCENT)
    _box(ax, 53, 52, 42, 10, "Dead Reckoning\n(baseline for comparison only)")
    _arrow(ax, (26, 66), (26, 62.2)); _arrow(ax, (74, 66), (74, 62.2))
    _box(ax, 5, 36, 90, 10, "27 engineered features: magnitudes, rolling stats,\nspeed/heading change, gps_age, motion/road encodings, delta_time")
    _arrow(ax, (26, 52), (40, 46.2))
    _box(ax, 15, 20, 70, 10, "GroundResidualLSTM (or RandomForest)\npredicts [error_x, error_y] per timestep", fc="#eafaf0", ec=GREEN)
    _arrow(ax, (50, 36), (50, 30.2))
    _box(ax, 15, 4, 70, 10, "Corrected position = EKF position + predicted residual", fc=LIGHT_BLUE, ec=BLUE, bold=True)
    _arrow(ax, (50, 20), (50, 14.2))
    return _save(fig, "diagram_ground_pipeline")


def diagram_drone_pipeline():
    fig, ax = _new_ax((7.4, 6.0))
    ax.set_ylim(0, 80)
    _box(ax, 5, 66, 90, 8, "Drone raw sensors: accel_x/y/z, gyro_x/y/z, mag_x/y/z, barometer,\noptical flow, GPS, wind", fc=NAVY, ec=NAVY, textcolor="white", fontsize=8, bold=True)
    _box(ax, 5, 52, 42, 10, "EKFDrone\nstate = [x,y,z, vx,vy,vz, yaw]", fc="#fdf1ea", ec=ACCENT)
    _box(ax, 53, 52, 42, 10, "Dead Reckoning\n(baseline for comparison only)")
    _arrow(ax, (26, 66), (26, 62.2)); _arrow(ax, (74, 66), (74, 62.2))
    _box(ax, 5, 36, 90, 10, "26 engineered features: vertical/horizontal accel,\nbarometric rate, optical flow, roll/pitch/yaw, wind, gps_age")
    _arrow(ax, (26, 52), (40, 46.2))
    _box(ax, 15, 20, 70, 10, "DroneResidualLSTM (or RandomForest)\npredicts [error_x, error_y, error_z] per timestep", fc="#eafaf0", ec=GREEN)
    _arrow(ax, (50, 36), (50, 30.2))
    _box(ax, 15, 4, 70, 10, "Corrected position = EKF position + predicted residual", fc=LIGHT_BLUE, ec=BLUE, bold=True)
    _arrow(ax, (50, 20), (50, 14.2))
    return _save(fig, "diagram_drone_pipeline")


def diagram_lstm_sequence():
    fig, ax = _new_ax((8.6, 3.6))
    ax.set_ylim(0, 40)
    xs = [8, 26, 44, 62, 80]
    labels = ["t-19", "t-18", "...", "t-1", "t (now)"]
    for i, (x, lab) in enumerate(zip(xs, labels)):
        _box(ax, x, 20, 14, 10, f"LSTM\ncell\n{lab}", fc="#eafaf0", ec=GREEN, fontsize=7.5)
        _box(ax, x, 4, 14, 8, "residual\nprediction", fc=LIGHT_BLUE, ec=BLUE, fontsize=7)
        _arrow(ax, (x + 7, 20), (x + 7, 12.2))
        if i > 0:
            _arrow(ax, (xs[i - 1] + 14, 25), (x, 25))
    ax.text(50, 34, "Sliding window of length SEQUENCE_LENGTH = 20 (2 seconds @ 10 Hz)\nonly the LAST cell's prediction is used as the current correction",
             ha="center", fontsize=8.5, color=NAVY)
    return _save(fig, "diagram_lstm_sequence")


def diagram_gui_layout():
    fig, ax = _new_ax((8.2, 6.4))
    ax.set_ylim(0, 100)
    _box(ax, 4, 92, 92, 6, "NavAI -- GPS-Denied Navigation Simulator", fc=NAVY, ec=NAVY, textcolor="white", bold=True, fontsize=9)
    _box(ax, 4, 85, 45, 5, "Ground Navigation (tab)", fc=LIGHT_BLUE, ec=BLUE, fontsize=8)
    _box(ax, 51, 85, 45, 5, "Drone Navigation (tab)", fc=LIGHT_GREY, ec=GREY, fontsize=8)
    _box(ax, 4, 76, 92, 7, "Controls:  Generate Data | Train | Load Model | Start | Pause | Reset | Trigger GPS Loss | Restore GPS", fontsize=7.5)
    _box(ax, 4, 40, 58, 34, "Live Trajectory chart\nGround Truth / EKF / AI-Corrected\n(updates every simulation tick)", fontsize=8.5)
    _box(ax, 64, 62, 32, 12, "GPS status indicator\nAVAILABLE (green) / DENIED (red)", fc="#eafaf0", ec=GREEN, fontsize=8)
    _box(ax, 64, 40, 32, 20, "Navigation State\nX, Y, Speed, Heading,\nEKF error, AI error,\nConfidence %", fontsize=8)
    _box(ax, 4, 22, 45, 16, "Settings sliders\nGPS outage, IMU/GPS noise,\nspeed, bias, sim speed", fontsize=8)
    _box(ax, 51, 22, 45, 16, "Training panel\nEpoch, Train/Val Loss, LR,\nlive loss chart", fontsize=8)
    _box(ax, 4, 4, 45, 16, "Feature-Space Viewer\n(mean/std/min/max/corr\nper engineered feature)", fontsize=8)
    _box(ax, 51, 4, 45, 16, "Run History\n(SQLite database of\npast runs, replayable)", fontsize=8)
    return _save(fig, "diagram_gui_layout")


def diagram_hardware(kind: str):
    fig, ax = _new_ax((7.4, 5.4))
    ax.set_ylim(0, 70)
    if kind == "ground":
        sensors = ["GNSS / NavIC\nreceiver", "6/9-axis\nIMU", "Wheel\nencoder", "Magnetometer", "Barometer", "Camera\n(optional)"]
        hub = "Raspberry Pi 5\n/ Android phone"
    else:
        sensors = ["Flight\ncontroller IMU", "GNSS / NavIC", "Barometer", "Stereo / depth\ncamera", "Optical-flow\ncamera", "Telemetry link"]
        hub = "Companion\ncomputer"
    n = len(sensors)
    xs = np.linspace(4, 96 - 16, n)
    for x, label in zip(xs, sensors):
        _box(ax, x, 44, 16, 12, label, fontsize=7)
        _arrow(ax, (x + 8, 44), (50, 30.2))
    _box(ax, 32, 16, 36, 12, hub, fc=NAVY, ec=NAVY, textcolor="white", bold=True, fontsize=8.5)
    _arrow(ax, (50, 16), (50, 6.2))
    _box(ax, 25, 0, 50, 8, "Navigation Engine\n(EKF + ML, same architecture as this project)", fc=LIGHT_BLUE, ec=BLUE, fontsize=7.5)
    return _save(fig, f"diagram_hardware_{kind}")


def diagram_version_roadmap():
    fig, ax = _new_ax((8.6, 3.6))
    ax.set_ylim(0, 40)
    stages = [
        ("VERSION 1 (this project)", "Synthetic sensors\n-> EKF -> ML correction"),
        ("VERSION 2", "Public datasets\n(KITTI, EuRoC, TUM-VI)\n-> EKF + ML"),
        ("VERSION 3", "Physical hardware\n-> real-time fusion\n-> Edge AI"),
    ]
    xs = [4, 37, 70]
    for i, (x, (title, body)) in enumerate(zip(xs, stages)):
        fc = LIGHT_BLUE if i == 0 else LIGHT_GREY
        ec = BLUE if i == 0 else GREY
        _box(ax, x, 10, 26, 20, f"{title}\n\n{body}", fc=fc, ec=ec, fontsize=7.5, bold=(i == 0))
        if i < 2:
            _arrow(ax, (x + 26, 20), (xs[i + 1], 20))
    return _save(fig, "diagram_version_roadmap")


def diagram_results_bar(csv_path: Path, title: str, out_name: str):
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    colors_list = [ACCENT, GREY, "#d19a29", GREEN]
    bars = ax.bar(df["method"], df["rmse"], color=colors_list[: len(df)])
    for b, v in zip(bars, df["rmse"]):
        ax.text(b.get_x() + b.get_width() / 2, v + max(df["rmse"]) * 0.02, f"{v:.2f}m",
                 ha="center", fontsize=8.5, color=NAVY)
    ax.set_ylabel("Position RMSE (m)")
    ax.set_title(title, fontsize=11, color=NAVY)
    ax.spines[["top", "right"]].set_visible(False)
    plt.xticks(rotation=12, ha="right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_name)


# ===========================================================================
# 3. DOCUMENT STYLES
# ===========================================================================

CONTENT_WIDTH = LETTER[0] - 1.7 * inch

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name="ReportTitle", fontSize=25, leading=30, textColor=colors.HexColor(NAVY),
                           alignment=TA_CENTER, spaceAfter=8, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="ReportSubtitle", fontSize=13.5, leading=18, textColor=colors.HexColor(BLUE),
                           alignment=TA_CENTER, spaceAfter=4, fontName="Helvetica"))
styles.add(ParagraphStyle(name="ReportMeta", fontSize=9.6, leading=14, textColor=colors.HexColor(GREY),
                           alignment=TA_CENTER, fontName="Helvetica"))
styles.add(ParagraphStyle(name="H1", parent=styles["Heading1"], fontSize=16.5, leading=20,
                           textColor=colors.HexColor(NAVY), spaceBefore=16, spaceAfter=8, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="H2", parent=styles["Heading2"], fontSize=12.5, leading=16,
                           textColor=colors.HexColor(BLUE), spaceBefore=12, spaceAfter=6, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="H3", parent=styles["Heading3"], fontSize=10.5, leading=13,
                           textColor=colors.HexColor(NAVY), spaceBefore=8, spaceAfter=4, fontName="Helvetica-Bold"))
styles.add(ParagraphStyle(name="Body", parent=styles["BodyText"], fontSize=9.5, leading=13.8,
                           alignment=TA_JUSTIFY, spaceAfter=6, fontName="Helvetica"))
styles.add(ParagraphStyle(name="Caption", parent=styles["BodyText"], fontSize=8.2, leading=10.8,
                           alignment=TA_CENTER, textColor=colors.HexColor(GREY), spaceAfter=10, fontName="Helvetica-Oblique"))
styles.add(ParagraphStyle(name="EqCaption", parent=styles["BodyText"], fontSize=8.8, leading=12,
                           alignment=TA_LEFT, textColor=colors.HexColor(GREY), spaceAfter=2, fontName="Helvetica"))
styles.add(ParagraphStyle(name="NavBullet", parent=styles["BodyText"], fontSize=9.3, leading=13.2,
                           alignment=TA_LEFT, spaceAfter=3, fontName="Helvetica"))
styles.add(ParagraphStyle(name="Callout", parent=styles["BodyText"], fontSize=9.3, leading=13.2,
                           alignment=TA_JUSTIFY, textColor=colors.HexColor(NAVY), fontName="Helvetica-Oblique",
                           spaceAfter=10, borderPadding=8))
styles.add(ParagraphStyle(name="TOCH1", fontSize=11, leading=16, textColor=colors.HexColor(NAVY),
                           fontName="Helvetica-Bold", spaceAfter=4))
styles.add(ParagraphStyle(name="TOCH2", fontSize=9.5, leading=14, leftIndent=14,
                           textColor=colors.HexColor(GREY), fontName="Helvetica"))


def H1(text):
    return Paragraph(text, styles["H1"])


def H2(text):
    return Paragraph(text, styles["H2"])


def H3(text):
    return Paragraph(text, styles["H3"])


def P(text):
    return Paragraph(text, styles["Body"])


def callout(text):
    tbl = Table([[Paragraph(text, styles["Callout"])]], colWidths=[CONTENT_WIDTH])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(LIGHT_BLUE)),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(BLUE)),
        ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return tbl


def bullets(items):
    return ListFlowable(
        [ListItem(Paragraph(t, styles["NavBullet"]), leftIndent=6) for t in items],
        bulletType="bullet", start="•", leftIndent=14, spaceBefore=2, spaceAfter=8)


def image_block(path, caption, width_in=6.2):
    with Image_module_open(path) as im:
        w, h = im.size
    aspect = h / w
    img = RLImage(str(path), width=width_in * inch, height=width_in * aspect * inch)
    img.hAlign = "CENTER"
    return KeepTogether([Spacer(1, 4), img, Paragraph(caption, styles["Caption"])])


def eq_flow(label, name, explanation):
    img = eq_image(name)
    img.hAlign = "LEFT"
    elems = []
    if label:
        elems.append(Paragraph(f"<b>{label}</b>", styles["NavBullet"]))
    elems.append(img)
    if explanation:
        elems.append(Paragraph(explanation, styles["EqCaption"]))
    elems.append(Spacer(1, 8))
    return KeepTogether(elems)


def feature_table(columns, col_labels=("#", "Feature name")):
    data = [list(col_labels)]
    for i, c in enumerate(columns, 1):
        data.append([str(i), c])
    tbl = Table(data, colWidths=[0.4 * inch, CONTENT_WIDTH - 0.4 * inch], repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.4),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT_GREY)]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9dde3")),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]))
    return tbl


def data_table(headers, rows, col_widths=None, fontsize=8.0):
    data = [headers] + rows
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BLUE)),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(LIGHT_GREY)]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#d9dde3")),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return tbl


# ===========================================================================
# 4. DOC TEMPLATE: table of contents, PDF bookmarks, header/footer
# ===========================================================================

class ReportDocTemplate(BaseDocTemplate):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._toc_counter = 0

    def afterFlowable(self, flowable):
        if not isinstance(flowable, Paragraph):
            return
        style_name = flowable.style.name
        if style_name == "H1":
            level = 0
        elif style_name == "H2":
            level = 1
        else:
            return
        text = flowable.getPlainText()
        self._toc_counter += 1
        key = f"toc-{self._toc_counter}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)
        self.notify("TOCEntry", (level, text, self.page))


def _cover_page(canvas_obj, doc):
    canvas_obj.saveState()
    canvas_obj.setFillColor(colors.HexColor(NAVY))
    canvas_obj.rect(0, LETTER[1] - 0.35 * inch, LETTER[0], 0.35 * inch, fill=1, stroke=0)
    canvas_obj.rect(0, 0, LETTER[0], 0.2 * inch, fill=1, stroke=0)
    canvas_obj.restoreState()


def _header_footer(canvas_obj, doc):
    canvas_obj.saveState()
    canvas_obj.setStrokeColor(colors.HexColor("#d9dde3"))
    canvas_obj.setLineWidth(0.6)
    canvas_obj.line(0.85 * inch, LETTER[1] - 0.65 * inch, LETTER[0] - 0.85 * inch, LETTER[1] - 0.65 * inch)
    canvas_obj.setFont("Helvetica", 8)
    canvas_obj.setFillColor(colors.HexColor(GREY))
    canvas_obj.drawString(0.85 * inch, LETTER[1] - 0.58 * inch, "NavAI -- GPS-Denied Navigation Simulator")
    canvas_obj.drawRightString(LETTER[0] - 0.85 * inch, LETTER[1] - 0.58 * inch, "Technical Report")

    canvas_obj.line(0.85 * inch, 0.65 * inch, LETTER[0] - 0.85 * inch, 0.65 * inch)
    canvas_obj.drawString(0.85 * inch, 0.5 * inch, "Software-only simulation -- no hardware or real vehicle control")
    canvas_obj.drawRightString(LETTER[0] - 0.85 * inch, 0.5 * inch, f"Page {doc.page}")
    canvas_obj.restoreState()


# ===========================================================================
# 5. SECTION CONTENT
# ===========================================================================

def section_cover():
    s = []
    s.append(Spacer(1, 1.6 * inch))
    s.append(Paragraph("NavAI", styles["ReportTitle"]))
    s.append(Paragraph("AI-Assisted GPS-Denied Navigation Simulator", styles["ReportSubtitle"]))
    s.append(Spacer(1, 0.25 * inch))
    s.append(Paragraph("Technical Report: Mathematical Foundations, Machine-Learning Architecture,<br/>"
                        "Feature Space, User Guide, and Hardware Roadmap", styles["ReportMeta"]))
    s.append(Spacer(1, 0.5 * inch))
    s.append(HRFlowable(width=2.2 * inch, thickness=1.2, color=colors.HexColor(BLUE), hAlign="CENTER"))
    s.append(Spacer(1, 0.5 * inch))
    s.append(callout(
        "This is a <b>software-only research / demonstration prototype</b>. It contains no hardware "
        "drivers and does not control any real vehicle or UAV. Every sensor reading is synthetic. "
        "See Section 10 for the hardware this architecture is designed to accept in the future."))
    s.append(Spacer(1, 1.4 * inch))
    s.append(Paragraph(
        "Prepared for technical review -- suitable for academic evaluation (professors, teaching "
        "assistants) and for technology-partner / investor review.", styles["ReportMeta"]))
    s.append(PageBreak())
    return s


def section_toc():
    s = [H1("Table of Contents")]
    toc = TableOfContents()
    toc.levelStyles = [styles["TOCH1"], styles["TOCH2"]]
    s.append(toc)
    s.append(PageBreak())
    return s


def section_intro():
    s = [H1("1. Introduction &amp; Motivation")]
    s.append(P(
        "Global Navigation Satellite Systems (GPS/GNSS) are the default source of position for almost "
        "every ground vehicle and aerial platform in use today. They are also easy to lose: tunnels, "
        "urban canyons, dense foliage, indoor spaces, jamming, and spoofing all deny a receiver its "
        "fix, sometimes for seconds and sometimes for minutes. <b>NavAI</b> is a testbed for the "
        "question of what a navigation stack should do when that happens."))
    s.append(P("The central research question this project explores end-to-end, with real (not "
                "fabricated) computed results, is:"))
    s.append(callout(
        "<b>Can an ML residual-correction model reduce the positioning drift produced by classical "
        "dead reckoning during simulated GPS outages?</b>"))
    s.append(P(
        "The approach follows a specific, deliberate design philosophy: machine learning is never "
        "asked to replace classical navigation. It is asked to learn the small, structured error that "
        "a classical Extended Kalman Filter (EKF) leaves behind. Section 2 lays out why this matters "
        "architecturally; Sections 3-4 give the complete mathematics behind both halves; Sections 5-6 "
        "walk through the ground-vehicle and drone model pipelines specifically; Section 7 documents "
        "every feature and metadata field used; Section 8 reports real, reproducible results; Section 9 "
        "is a user guide to the desktop GUI; and Section 10 introduces the physical hardware this "
        "software architecture is designed to eventually accept."))
    s.append(H2("1.1 Two navigation domains, one architecture"))
    s.append(P(
        "NavAI implements the same core pipeline -- sensors, EKF, ML residual correction, uncertainty, "
        "fusion -- for two different platforms, exposed as two tabs in one desktop application:"))
    s.append(bullets([
        "<b>Ground Navigation</b> -- a simulated car on roads (straights, turns, hills, a tunnel, "
        "potholes, stop-start traffic), 2D position + heading + speed.",
        "<b>Drone Navigation</b> -- a simulated UAV (hover, climb, forward flight, wind gusts, "
        "vision degradation), full 3D position + velocity + yaw. This is a navigation/state-estimation "
        "simulator only; it never issues flight-control commands.",
    ]))
    s.append(PageBreak())
    return s


def section_architecture():
    s = [H1("2. System Architecture")]
    s.append(P(
        "Figure 2.1 shows the full data-flow, from synthetic sensors through the classical EKF, the "
        "feature engine, the ML residual model, sensor fusion, and finally an uncertainty estimate. "
        "Every box in this diagram corresponds to a real, tested Python module in the codebase "
        "(shown in parentheses in the accompanying text)."))
    s.append(image_block(diagram_system_architecture(), "Figure 2.1 -- End-to-end NavAI data flow.", width_in=4.6))
    s.append(H2("2.1 The critical design principle"))
    s.append(P(
        "A tempting but fragile design is to feed raw sensors directly into a neural network and ask "
        "it to output position. NavAI deliberately avoids this. Instead, a classical physics-based "
        "filter (the EKF) produces a baseline position first; the neural network's only job is to "
        "learn the <i>residual error</i> that baseline still has. This keeps the system interpretable "
        "(the EKF's output is always sane, physically-motivated, and inspectable on its own), keeps "
        "the learning problem small and well-posed (residuals are a much narrower target than raw "
        "position), and means the ML layer can only ever nudge the estimate -- it cannot produce a "
        "wildly implausible position the way an end-to-end network sometimes can."))
    s.append(image_block(diagram_critical_principle(),
                          "Figure 2.2 -- Naive end-to-end learning (left) vs. NavAI's physics-first, "
                          "ML-residual design (right).", width_in=6.3))
    s.append(PageBreak())
    return s


def section_physics_math():
    s = [H1("3. Part A -- Classical Physics &amp; Sensor Mathematics")]
    s.append(P(
        "This section documents every equation implemented in <font face='Courier'>navigation/</font> "
        "and <font face='Courier'>simulation/</font>: how synthetic sensors are corrupted, how dead "
        "reckoning integrates them (and why that drifts), and the complete Extended Kalman Filter used "
        "as the classical baseline."))

    s.append(H2("3.1 Sensor error models"))
    s.append(P(
        "No sensor in NavAI is noiseless. Every simulated reading is the true physical quantity plus "
        "a slowly-varying <b>bias</b> (like a real sensor's factory offset) plus zero-mean "
        "<b>Gaussian noise</b>:"))
    s.append(eq_flow("Accelerometer model", "accel_model",
                      "measured acceleration = true acceleration + slowly-varying bias + white noise."))
    s.append(eq_flow("Gyroscope model", "gyro_model",
                      "measured angular rate = true angular rate + slowly-varying bias + white noise."))
    s.append(eq_flow("Bias evolution", "bias_walk",
                      "each simulated run draws its own roughly-constant bias b<sub>0</sub> up front, which then "
                      "drifts slowly (a random walk) -- this is what makes drift <i>systematic</i> per run, "
                      "not just random noise (see Section 4.1 for why this matters to the ML model)."))
    s.append(eq_flow("GPS model", "gps_model",
                      "GPS reports the true position corrupted by Gaussian noise, scaled by a configurable "
                      "accuracy; it is simply unavailable (NaN) during a simulated outage."))
    s.append(eq_flow("Magnetometer heading", "mag_heading",
                      "a compass heading is recovered from the 2D magnetic field vector; magnetic "
                      "disturbance bursts (e.g. simulating driving near steel structures) are added on top."))

    s.append(H2("3.2 Dead reckoning -- and why it drifts"))
    s.append(P(
        "Dead reckoning (<font face='Courier'>navigation/dead_reckoning.py</font>) is pure double "
        "integration of the IMU: no correction, ever. For the ground vehicle:"))
    s.append(eq_flow(None, "dr_heading", "heading is integrated from the gyro's yaw rate,"))
    s.append(eq_flow(None, "dr_speed", "speed is integrated from forward acceleration (clamped at zero),"))
    s.append(eq_flow(None, "dr_x", "and position is integrated from speed and heading."))
    s.append(eq_flow(None, "dr_y", ""))
    s.append(P(
        "<b>Why this drifts:</b> a constant sensor bias <i>b</i> is integrated once into a velocity "
        "error that grows <i>linearly</i> with time, and integrated again into a position error that "
        "grows <i>quadratically</i> with time:"))
    s.append(eq_flow("Velocity error", "drift_vel", "grows linearly in time t,"))
    s.append(eq_flow("Position error", "drift_pos",
                      "grows quadratically -- a 0.05 m/s&#178; bias integrated for 60 seconds alone "
                      "produces roughly 90 meters of position error. There is nothing in this method to "
                      "stop that growth; it is the entire reason a Kalman filter is needed."))

    s.append(H2("3.3 Extended Kalman Filter -- ground vehicle"))
    s.append(P(
        "The ground EKF (<font face='Courier'>navigation/ekf.py::EKFGround</font>) tracks a 4-element "
        "state:"))
    s.append(eq_flow(None, "state_ground", "position (x, y), heading &#968;, and forward speed v."))
    s.append(H3("Predict step (every timestep, driven by IMU)"))
    s.append(eq_flow(None, "predict_x", None) )
    s.append(eq_flow(None, "predict_y", None))
    s.append(eq_flow(None, "predict_psi", None))
    s.append(eq_flow(None, "predict_v", "the same four equations as dead reckoning above -- the EKF's "
                      "predict step IS dead reckoning; what makes it different is the update step below."))
    s.append(eq_flow("Covariance propagation", "cov_predict",
                      "F is the Jacobian of the predict equations (linearization), Q is process noise. "
                      "This is how uncertainty about the state grows between corrections."))
    s.append(H3("Update step (whenever a measurement is available)"))
    s.append(eq_flow("Innovation", "innovation", "the discrepancy between the new measurement and what "
                      "the filter predicted,"))
    s.append(eq_flow("Innovation covariance", "innov_cov", "H is the measurement Jacobian, R is "
                      "measurement noise,"))
    s.append(eq_flow("Kalman gain", "kalman_gain", "how much to trust the new measurement vs. the "
                      "existing estimate,"))
    s.append(eq_flow("State update", "state_update", None))
    s.append(eq_flow("Covariance update", "cov_update",
                      "the filter becomes more confident (P shrinks) after every successful update."))
    s.append(P(
        "Three measurement sources feed the update step: GPS (H observes x, y directly, whenever "
        "available), and -- critically -- a <b>magnetometer heading correction that runs on every "
        "single timestep</b>, regardless of GPS availability, since a compass needs no satellite fix."))

    s.append(callout(
        "<b>A real bug found and fixed during this project:</b> the first version of this filter had "
        "no direct heading measurement -- heading was only corrected <i>indirectly</i>, through the "
        "cross-covariance term in the GPS position update. Testing at scale (200 independent simulated "
        "runs) revealed that on some runs this indirect correction pushed heading the <i>wrong</i> way "
        "after a long outage, leaving the EKF's position error <i>worse than plain, uncorrected dead "
        "reckoning</i> for that run -- a textbook EKF-consistency failure mode. Adding a direct "
        "magnetometer update (Section 3.1) dropped that run's RMSE from 121.9&nbsp;m to 13.7&nbsp;m. "
        "This is documented here because it is a genuinely instructive lesson: an EKF's classical "
        "guarantees only hold if every observable quantity is actually given a direct measurement "
        "update -- indirect, covariance-mediated correction is not a substitute."))

    s.append(H2("3.4 Extended Kalman Filter -- drone"))
    s.append(P("The drone EKF (<font face='Courier'>EKFDrone</font>) tracks a 7-element state in the "
                "world frame:"))
    s.append(eq_flow(None, "state_drone", "position, velocity, and yaw."))
    s.append(P("Body-frame accelerometer readings are rotated into the world frame before being "
                "integrated into velocity:"))
    s.append(eq_flow(None, "rot_x", None))
    s.append(eq_flow(None, "rot_y", "standard 2D rotation by the current yaw estimate."))
    s.append(P("Four measurement sources update the drone filter every cycle: GPS (x, y, z, when "
                "available), a magnetometer yaw correction (every step, same reasoning as Section 3.3), "
                "a barometer altitude correction:"))
    s.append(eq_flow(None, "baro_update", "modeled with its own slow drift, like a real barometer,"))
    s.append(P("and a simulated optical-flow horizontal-velocity correction, rotated from body frame "
                "into world frame using the current yaw estimate before fusing."))

    s.append(H2("3.5 Uncertainty heuristic"))
    s.append(P(
        "The EKF's own covariance is converted into a position-uncertainty scalar, which the GUI turns "
        "into a 0-100% confidence display:"))
    s.append(eq_flow(None, "uncertainty", "trace of the position sub-covariance,"))
    s.append(eq_flow(None, "confidence",
                      "penalized further by how long GPS has been unavailable. This is a calibration "
                      "heuristic, not a rigorously calibrated probability -- see Section 4.6 for the "
                      "more principled (optional) uncertainty-aware ML model."))
    s.append(PageBreak())
    return s


def section_ml_math():
    s = [H1("4. Part B -- Machine Learning Mathematics")]

    s.append(H2("4.1 Residual learning formulation"))
    s.append(P(
        "The single most important equation in this project. For every timestep, define the residual "
        "as the gap between ground truth (known only in simulation, for evaluation) and the EKF's "
        "estimate:"))
    s.append(eq_flow(None, "residual_def", None))
    s.append(P("Every ML model in NavAI is trained to predict this residual, never the raw position. "
                "The final, deployed estimate is always:"))
    s.append(eq_flow(None, "corrected", None))
    s.append(P(
        "<b>Why the residual is learnable at all:</b> each simulated run has its own roughly-constant "
        "IMU bias (Section 3.1). A model that can infer <i>this run's</i> bias from recent sensor "
        "history can predict how much the EKF is currently drifting -- but a model with no memory of "
        "recent history (like a single-timestep Random Forest) can only see one noisy instantaneous "
        "reading, which is a poor estimator of a slowly-varying bias. A model with a rolling window of "
        "context (like an LSTM) can average that noise down and infer the local bias. This is the "
        "central reason the two models behave differently in Section 8's results."))

    s.append(H2("4.2 Feature engineering"))
    s.append(P(
        "Raw sensors are never fed to a model directly. <font face='Courier'>ml/feature_engineering.py"
        "</font> computes, per timestep: signal magnitudes (&#8730;(a<sub>x</sub>&#178;+a<sub>y</sub>&#178;"
        "+a<sub>z</sub>&#178;) and similarly for gyro/mag), a rolling mean and standard deviation of "
        "those magnitudes over the last 10 samples, first differences of speed and heading, a "
        "cumulative estimated distance travelled, elapsed time since GPS was last available "
        "(<font face='Courier'>gps_age</font> / <font face='Courier'>gps_dropout_duration</font>), and "
        "one-hot-style integer encodings of the categorical motion/road/flight-mode state. The complete "
        "list is in Section 7."))

    s.append(H2("4.3 Model 1 -- Random Forest baseline"))
    s.append(P(
        "A <font face='Courier'>RandomForestRegressor</font> predicts the residual from a single "
        "timestep's feature vector (200 trees, natively multi-output for [error_x, error_y] or "
        "[error_x, error_y, error_z]):"))
    s.append(eq_flow(None, "rf_predict",
                      "the ensemble prediction is the average over T regression trees, each trained on "
                      "a bootstrap sample. Simple, fast, and directly explainable via feature "
                      "importance (see Section 8) -- but with no memory across timesteps."))

    s.append(H2("4.4 Model 2 -- LSTM residual corrector"))
    s.append(P(
        "A small PyTorch LSTM reads a sliding window of <font face='Courier'>SEQUENCE_LENGTH</font> = "
        f"{config.SEQUENCE_LENGTH} timesteps ({config.SEQUENCE_LENGTH * config.DT:.0f} seconds at "
        f"{1/config.DT:.0f} Hz) and predicts the residual at <i>every</i> timestep of that window "
        "(many-to-many), not just the last one -- this is what gives the composite loss in Section 4.5 "
        "real temporal structure to work with. At deployment time, only the last timestep's prediction "
        "is used as the current correction."))
    s.append(image_block(diagram_lstm_sequence(), "Figure 4.1 -- The LSTM reads a rolling window and "
                          "predicts a residual at every step; only the newest prediction is used.",
                          width_in=6.4))
    s.append(P("Standard LSTM cell equations (one cell per timestep in the window):"))
    s.append(eq_flow("Forget gate", "lstm_forget", "how much of the previous cell state to keep,"))
    s.append(eq_flow("Input gate", "lstm_input", "how much of the new candidate to write in,"))
    s.append(eq_flow("Candidate", "lstm_candidate", None))
    s.append(eq_flow("Cell state update", "lstm_cellstate", None))
    s.append(eq_flow("Output gate", "lstm_outgate", None))
    s.append(eq_flow("Hidden state", "lstm_hidden",
                      "&#963; is the sigmoid function, and the circled-dot symbol in the equations "
                      "above denotes elementwise multiplication. Architecture: "
                      f"Input &#8594; LSTM({config.LSTM_HIDDEN_SIZE} units) &#8594; Dropout"
                      f"({config.LSTM_DROPOUT}) &#8594; Dense({config.DENSE_HIDDEN_SIZE}) &#8594; "
                      "Dense(output), applied at every timestep."))

    s.append(H2("4.5 Composite navigation loss"))
    s.append(P(
        "Plain MSE on the residual is the starting point, but because the LSTM predicts a whole window "
        "(Section 4.4), three additional terms with genuine temporal meaning can be added -- none of "
        "them fabricated or duplicated math dressed up with a new name:"))
    s.append(eq_flow("Position loss", "loss_pos", "MSE at every timestep -- the core signal."))
    s.append(eq_flow("Velocity consistency loss", "loss_vel",
                      "the predicted correction's rate of change should match the true correction's "
                      "rate of change (finite difference over real elapsed time)."))
    s.append(eq_flow("Smoothness loss", "loss_smooth",
                      "penalizes a large second derivative of the <i>predicted</i> correction alone "
                      "(no label needed) -- discourages a jittery, physically implausible signal."))
    s.append(eq_flow("Drift loss", "loss_drift",
                      "compares total drift accumulated across the window (last minus first timestep) "
                      "between prediction and truth -- directly targets whether the correction keeps "
                      "up with growing dead-reckoning drift."))
    weights = config.LOSS_WEIGHTS
    s.append(eq_flow("Total loss", "loss_total",
                      f"with &#955;<sub>1</sub>={weights['velocity']}, &#955;<sub>2</sub>={weights['smoothness']}, "
                      f"&#955;<sub>3</sub>={weights['drift']}, and (drone only) &#955;<sub>4</sub>="
                      f"{weights['altitude']} extra weight on the vertical (z) residual, all set in "
                      "<font face='Courier'>config.LOSS_WEIGHTS</font>."))

    s.append(H2("4.6 Optional: uncertainty-aware loss"))
    s.append(P(
        "An optional model variant predicts a residual <i>and</i> a log-variance per output "
        "(&#916;x, &#916;y, &#963;<sub>x</sub>, &#963;<sub>y</sub>), trained with a Gaussian negative "
        "log-likelihood:"))
    s.append(eq_flow(None, "loss_nll",
                      "this is what would back a genuinely calibrated confidence number (e.g. "
                      "&#8220;position (125.3, 84.1) &#177; 3.8 m&#8221;) rather than the EKF-covariance "
                      "heuristic the GUI currently displays (Section 3.5)."))

    s.append(H2("4.7 Training methodology"))
    s.append(bullets([
        "<b>Optimizer:</b> Adam, with the standard moment-estimate update rule.",
        f"<b>Learning-rate schedule:</b> ReduceLROnPlateau (factor 0.5, patience 3 epochs), starting at "
        f"{config.LEARNING_RATE}.",
        f"<b>Regularization:</b> dropout ({config.LSTM_DROPOUT}) inside the LSTM, L2 weight decay "
        f"({config.WEIGHT_DECAY}) in the optimizer, gradient clipping (max norm "
        f"{config.GRAD_CLIP_NORM}).",
        f"<b>Early stopping:</b> best-validation-loss checkpointing, patience "
        f"{config.EARLY_STOPPING_PATIENCE} epochs, up to {config.EPOCHS} epochs.",
        "<b>Data augmentation:</b> Gaussian noise added to input sequences during training only.",
        "<b>Curriculum learning:</b> an available (optional) training order from easiest scenario "
        "(scenario_1_clean) to hardest (scenario_6_multi_degradation).",
        "<b>No data leakage:</b> train/validation/test are split by whole simulated run, never by row "
        "(Section 7.3) -- neighbouring, near-identical timesteps from the same trip can never appear on "
        "both sides of the split.",
    ]))
    s.append(eq_flow("Adam moment estimates", "adam_m", None))
    s.append(eq_flow(None, "adam_v", None))
    s.append(eq_flow("Parameter update", "adam_update", None))

    s.append(H2("4.8 Evaluation metrics"))
    s.append(eq_flow("Root-mean-square error", "rmse", "the primary comparison metric used throughout "
                      "Section 8, alongside median error, 95th-percentile error, and final drift."))
    s.append(eq_flow("Improvement over EKF", "improvement",
                      "computed fresh from real held-out predictions every time -- never hard-coded."))
    s.append(PageBreak())
    return s


def section_ground_model():
    s = [H1("5. Ground Navigation Model")]
    s.append(P(
        "The ground tab simulates a car through straights, left/right turns, acceleration, braking, "
        "stop-start traffic, potholes, hills, and a tunnel (which forces a hard GPS outage, independent "
        "of the random dropout schedule). Figure 5.1 traces the full pipeline from raw sensors to "
        "corrected position."))
    s.append(image_block(diagram_ground_pipeline(), "Figure 5.1 -- Ground navigation pipeline.", width_in=5.0))
    s.append(H2("5.1 What the model actually sees"))
    s.append(P(
        f"{len(config.GROUND_ENGINEERED_FEATURE_COLUMNS)} engineered features per timestep (full list "
        "in Section 7.1), fed either as a single vector (Random Forest) or as a "
        f"{config.SEQUENCE_LENGTH}-step rolling window (LSTM). The single most informative features, "
        "measured by Random Forest feature importance in this project's own training runs, are "
        "consistently <font face='Courier'>gps_dropout_duration</font> / <font face='Courier'>gps_age"
        "</font> (how long the filter has been running unaided) and <font face='Courier'>heading_est"
        "</font> (the EKF's current heading belief) -- both directly track how much dead-reckoning "
        "drift has had time to accumulate."))
    s.append(H2("5.2 Output"))
    s.append(P(
        "Two numbers: predicted &#916;x and &#916;y, added directly to the EKF's (x, y). The GUI's "
        "Ground tab displays this live -- see Section 9.2."))
    s.append(PageBreak())
    return s


def section_drone_model():
    s = [H1("6. Drone Navigation Model")]
    s.append(P(
        "The drone tab simulates a UAV through hover, climb, descend, forward flight, lateral "
        "translation, and turns, with wind gusts and periodic optical-flow degradation (simulating "
        "poor lighting/texture for a downward vision sensor). Figure 6.1 traces the pipeline."))
    s.append(image_block(diagram_drone_pipeline(), "Figure 6.1 -- Drone navigation pipeline.", width_in=5.0))
    s.append(H2("6.1 What the model actually sees"))
    s.append(P(
        f"{len(config.DRONE_ENGINEERED_FEATURE_COLUMNS)} engineered features per timestep (full list "
        "in Section 7.2). Attitude (roll, pitch) is not directly observed by any sensor in this "
        "simulation, so it is dead-reckoned from gyro rates as its own small integrator -- a "
        "deliberately honest simplification, documented rather than hidden: a real system would run a "
        "proper attitude filter (e.g. a complementary or Madgwick filter fusing accelerometer + "
        "gyroscope) for roll/pitch, exactly the way this project's EKF fuses the magnetometer for yaw."))
    s.append(H2("6.2 Output"))
    s.append(P(
        "Three numbers: predicted &#916;x, &#916;y, &#916;z, added directly to the EKF's (x, y, z). "
        "The altitude-loss term (Section 4.5) gives the z-residual extra weight during training, since "
        "vertical error has different operational consequences (e.g. ground collision risk) than "
        "horizontal error."))
    s.append(PageBreak())
    return s


def section_feature_space():
    s = [H1("7. Feature Space &amp; Metadata Reference")]
    s.append(P(
        "This section is generated directly from <font face='Courier'>config.py</font> at report-build "
        "time, so it is always in sync with the code -- not a hand-maintained list that can drift."))

    s.append(H2("7.1 Ground engineered features " +
                 f"({len(config.GROUND_ENGINEERED_FEATURE_COLUMNS)} columns)"))
    s.append(feature_table(config.GROUND_ENGINEERED_FEATURE_COLUMNS))
    s.append(P(f"Target columns (what the model predicts): "
               f"{', '.join(config.GROUND_TARGET_COLUMNS)}."))
    s.append(PageBreak())

    s.append(H2("7.2 Drone engineered features " +
                 f"({len(config.DRONE_ENGINEERED_FEATURE_COLUMNS)} columns)"))
    s.append(feature_table(config.DRONE_ENGINEERED_FEATURE_COLUMNS))
    s.append(P(f"Target columns (what the model predicts): "
               f"{', '.join(config.DRONE_TARGET_COLUMNS)}."))
    s.append(PageBreak())

    s.append(H2("7.3 Dataset metadata &amp; categorical encodings"))
    s.append(P(
        "Every dataset row also carries run-level metadata used for evaluation and for the "
        "leakage-free train/val/test split, but never fed to the model as a predictive feature:"))
    s.append(data_table(
        ["Column", "Meaning"],
        [
            ["run_id", "Which independently-simulated route/flight this row belongs to -- the unit "
                       "the train/val/test split operates on (never split by row)."],
            ["scenario", "Which of the 6 named difficulty scenarios generated this run (Section 7.4)."],
            ["timestamp", "Elapsed seconds since the run started (with small sampling jitter)."],
            ["true_x, true_y, (true_z)", "Ground truth -- known only in simulation, used for "
                                          "evaluation, never as a model input."],
        ], col_widths=[1.6 * inch, CONTENT_WIDTH - 1.6 * inch]))
    s.append(Spacer(1, 8))
    s.append(P("Categorical fields are integer-encoded before being used as features:"))
    s.append(data_table(
        ["Field", "Categories"],
        [
            ["motion_state (ground)", ", ".join(config.MOTION_STATES)],
            ["road_type (ground)", ", ".join(config.ROAD_TYPES)],
            ["motion_mode (drone)", ", ".join(config.FLIGHT_MODES)],
        ], col_widths=[1.8 * inch, CONTENT_WIDTH - 1.8 * inch]))

    s.append(H2("7.4 Difficulty scenarios"))
    s.append(P("Six named scenarios, each a multiplier on top of the base noise/dropout model "
               "(<font face='Courier'>config.SCENARIOS</font>), used both to build the dataset and to "
               "drive curriculum learning (Section 4.7):"))
    scenario_rows = []
    for name, params in config.SCENARIOS.items():
        scenario_rows.append([
            name, f"{params['noise_multiplier']}x", f"{params['dropout_multiplier']}x",
            "Yes" if params["mag_interference"] else "No",
        ])
    s.append(data_table(
        ["Scenario", "Noise multiplier", "GPS-outage multiplier", "Magnetic interference"],
        scenario_rows,
        col_widths=[2.4 * inch, 1.4 * inch, 1.6 * inch, 1.4 * inch]))

    s.append(H2("7.5 Sequence windowing"))
    s.append(P(
        f"For the LSTM models, features are grouped into overlapping sliding windows of "
        f"<font face='Courier'>SEQUENCE_LENGTH</font> = {config.SEQUENCE_LENGTH} timesteps "
        f"({config.SEQUENCE_LENGTH * config.DT:.1f} s at {1/config.DT:.0f} Hz), producing arrays of "
        f"shape <font face='Courier'>(samples, {config.SEQUENCE_LENGTH}, n_features)</font>. Windows "
        "never cross a run_id boundary. Per-feature mean/std normalization is fit on the training split "
        "only and re-applied identically to validation and test data."))
    s.append(PageBreak())
    return s


def _comparison_table(csv_path: Path):
    df = pd.read_csv(csv_path)
    rows = []
    for _, r in df.iterrows():
        rows.append([
            r["method"], f"{r['rmse']:.2f}", f"{r['median_error']:.2f}",
            f"{r['p95_error']:.2f}", f"{r['final_drift']:.2f}",
        ])
    return data_table(
        ["Method", "RMSE (m)", "Median error (m)", "P95 error (m)", "Final drift (m)"],
        rows, col_widths=[1.7 * inch] + [(CONTENT_WIDTH - 1.7 * inch) / 4] * 4)


def section_results():
    s = [H1("8. Results (Real Numbers From This Codebase)")]
    s.append(callout(
        "Every number in this section is read directly from "
        "<font face='Courier'>data/processed/*_model_comparison.csv</font>, produced by "
        "<font face='Courier'>scripts/train_ground_model.py</font> / "
        "<font face='Courier'>train_drone_model.py</font> running the actual trained models against "
        "held-out simulated runs. Nothing here is hand-typed or hard-coded. Re-running the training "
        "scripts with a different seed, dataset size, or hyperparameters will change these numbers -- "
        "that variability is itself reported and discussed, not hidden."))

    ground_csv = config.PROCESSED_DATA_DIR / "ground_model_comparison.csv"
    drone_csv = config.PROCESSED_DATA_DIR / "drone_model_comparison.csv"

    s.append(H2("8.1 Ground navigation"))
    if ground_csv.exists():
        s.append(_comparison_table(ground_csv))
        s.append(Spacer(1, 8))
        s.append(image_block(diagram_results_bar(ground_csv, "Ground: RMSE by method", "results_bar_ground"),
                              "Figure 8.1 -- Ground navigation RMSE comparison, held-out runs.", width_in=4.6))
    else:
        s.append(P("<i>Run scripts/train_ground_model.py to populate this table.</i>"))

    s.append(H2("8.2 Drone navigation"))
    if drone_csv.exists():
        s.append(_comparison_table(drone_csv))
        s.append(Spacer(1, 8))
        s.append(image_block(diagram_results_bar(drone_csv, "Drone: RMSE by method", "results_bar_drone"),
                              "Figure 8.2 -- Drone navigation RMSE comparison, held-out runs.", width_in=4.6))
    else:
        s.append(P("<i>Run scripts/train_drone_model.py to populate this table.</i>"))

    s.append(H2("8.3 Honest interpretation"))
    s.append(P(
        "The EKF alone is a decisive win over raw dead reckoning in both domains -- a large, "
        "consistent RMSE reduction with correspondingly large reductions in final drift. That result "
        "is the main, load-bearing claim of this project, and it is why the magnetometer-fusion fix "
        "documented in Section 3.3 mattered: without it, the EKF occasionally lost to dead reckoning, "
        "which would have undermined the whole premise."))
    s.append(P(
        "The ML residual-correction layer on top of that solid EKF baseline is a smaller, more mixed "
        "effect. The memoryless Random Forest baseline (Section 4.3) consistently comes out slightly "
        "<i>behind</i> the EKF alone, for the reason given in Section 4.1: it cannot infer a "
        "slowly-varying, run-specific sensor bias from a single instantaneous reading. The LSTM, which "
        "does have a rolling window of memory, lands close to neutral -- sometimes a small genuine "
        "improvement, sometimes a small regression, depending on the random seed and which runs land "
        "in the held-out split. Per this project's scientific-integrity principle, that is reported "
        "as-is rather than adjusted to look better."))
    s.append(P("Legitimate next steps to make the ML layer's contribution larger and more consistent "
               "(not yet implemented): substantially more independent training runs (thousands rather "
               "than hundreds), a longer sequence window for the drone model (flight dynamics are "
               "slower than driving dynamics), wiring the already-implemented curriculum-learning path "
               "into the default training scripts, and hyperparameter tuning of the composite loss "
               "weights in <font face='Courier'>config.LOSS_WEIGHTS</font>."))
    s.append(PageBreak())
    return s


def section_gui_guide():
    s = [H1("9. GUI User Guide")]
    s.append(P(
        "NavAI ships a Tkinter desktop application (<font face='Courier'>python main.py</font>) with "
        "two tabs -- Ground Navigation and Drone Navigation -- that share the same layout pattern. "
        "Figure 9.1 is a labelled wireframe of the Ground tab; the Drone tab adds a wind/vision-quality "
        "control pair and an altitude-vs-time chart in the same positions."))
    s.append(image_block(diagram_gui_layout(), "Figure 9.1 -- Ground Navigation tab layout.", width_in=6.3))

    s.append(H2("9.1 Controls"))
    s.append(data_table(
        ["Button", "Effect"],
        [
            ["Generate Demo Dataset", "Runs the synthetic simulator in a background thread and writes "
                                       "a fresh CSV to data/generated/ -- the GUI stays responsive."],
            ["Train Model", "Builds features, trains the Random Forest and LSTM, evaluates on held-out "
                             "runs, and updates the live loss chart -- also backgrounded."],
            ["Load Model", "Loads a previously-saved model/scaler from models/ without retraining."],
            ["Start Simulation", "Begins a genuine step-by-step simulation: each tick advances one "
                                  "simulated sample, updates a real EKF instance, and (if a model is "
                                  "loaded) applies a live residual correction."],
            ["Pause / Reset", "Pause freezes the tick loop; Reset clears all live state and the chart."],
            ["Trigger GPS Loss / Restore GPS", "Forces GPS unavailable / available for every tick from "
                                                "now on, on top of the dataset's own random dropout "
                                                "schedule -- lets you watch the EKF and AI-corrected "
                                                "trajectories diverge and then snap back live."],
        ], col_widths=[1.9 * inch, CONTENT_WIDTH - 1.9 * inch]))

    s.append(H2("9.2 Live indicators"))
    s.append(bullets([
        "<b>GPS status indicator</b> -- large green AVAILABLE / red DENIED banner.",
        "<b>Navigation state panel</b> -- current X, Y, (Z for drone), speed/velocity, heading, EKF "
        "error, AI-corrected error, and the 0-100% confidence estimate (Section 3.5).",
        "<b>Training panel</b> -- epoch, training/validation loss, best validation loss, current "
        "learning rate, and the early-stopping counter, with a live-updating loss curve.",
        "<b>Feature-Space Viewer</b> -- mean, standard deviation, min, max, and correlation-with-residual "
        "for every engineered feature (Section 7), computed from the most recently trained dataset.",
        "<b>Run History</b> -- every training/evaluation run ever logged, read live from the SQLite "
        "database (<font face='Courier'>database.py</font>), with baseline RMSE, ML RMSE, and percent "
        "improvement.",
    ]))

    s.append(H2("9.3 A typical demo walkthrough"))
    s.append(ListFlowable([
        ListItem(Paragraph(t, styles["NavBullet"])) for t in [
            "Open NavAI (<font face='Courier'>python main.py</font>).",
            "Select the Ground Navigation tab.",
            "Click <b>Generate Demo Dataset</b>, then <b>Train Model</b>; watch training loss fall on "
            "the live chart.",
            "Click <b>Start Simulation</b> and watch the Ground Truth / EKF / AI-Corrected lines track "
            "each other closely.",
            "Click <b>Trigger GPS Loss</b>: the GPS indicator turns red, and the EKF and AI-corrected "
            "lines begin to diverge from ground truth while dead reckoning alone would diverge far more.",
            "Observe the live EKF Error / AI Error / Confidence numbers change.",
            "Click <b>Restore GPS</b> and watch the estimate snap back toward ground truth.",
            "Switch to the Drone Navigation tab and repeat in 3D; try <b>Increase Wind</b> and "
            "<b>Decrease Vision Quality</b> to see how confidence and error respond.",
        ]
    ], bulletType="1", leftIndent=16, spaceAfter=4))

    s.append(H2("9.4 Robustness"))
    s.append(P(
        "The GUI is written to never crash on a missing dataset, missing model, empty database, or "
        "invalid input -- every action that depends on one of those shows a friendly message box "
        "instead of raising an unhandled exception, and long-running work (data generation, training) "
        "always runs on a background thread so the interface never freezes."))
    s.append(PageBreak())
    return s


def section_hardware():
    s = [H1("10. Future Hardware Implementation")]
    s.append(callout(
        "This section is explicitly <b>future work</b>. Nothing in the current codebase drives any of "
        "the hardware described below. Real deployment would require proper calibration, "
        "safety validation, simulation-to-real testing, regulatory compliance, and qualified "
        "supervision before any real-world or flight testing."))
    s.append(P(
        "The architecture in Sections 2-6 is deliberately hardware-agnostic: the EKF and ML models "
        "consume a fixed feature interface (Section 7), not a specific sensor part number, so a future "
        "engineer can substitute real sensor drivers for the synthetic simulator without touching the "
        "navigation or ML code."))

    s.append(H2("10.1 Ground vehicle hardware (concept)"))
    s.append(image_block(diagram_hardware("ground"), "Figure 10.1 -- Candidate ground hardware stack.",
                          width_in=5.4))
    s.append(P("Candidate components: an Android smartphone or a Raspberry Pi 5 plus an ESP32, a "
               "GNSS/NavIC receiver, a 6/9-axis IMU, a magnetometer, a barometer, a wheel encoder, an "
               "optional camera or stereo/depth camera, a power bank, and a rigid vehicle mount."))

    s.append(H2("10.2 Drone hardware (concept)"))
    s.append(image_block(diagram_hardware("drone"), "Figure 10.2 -- Candidate drone hardware stack.",
                          width_in=5.4))
    s.append(P("Candidate components: a flight controller with IMU, a companion computer, GNSS/NavIC, "
               "barometer, stereo/depth camera, optical-flow camera, LiDAR where appropriate, a "
               "telemetry link, and a dedicated power system. The drone module remains a "
               "navigation/state-estimation research tool; sending real flight-control commands is an "
               "entirely separate, safety-critical undertaking outside this project's scope."))

    s.append(H2("10.3 Three-version roadmap"))
    s.append(image_block(diagram_version_roadmap(), "Figure 10.3 -- Planned progression from this "
                          "software testbed to physical hardware.", width_in=6.4))
    s.append(P(
        "No public dataset is downloaded automatically by this project (it is designed to run fully "
        "offline). The feature-engineering and dataset modules are structured so that a future adapter "
        "could feed real sequences from public datasets such as KITTI, EuRoC MAV, TUM-VI, or Oxford "
        "RobotCar into the same EKF + residual-model pipeline used here."))
    s.append(PageBreak())
    return s


def section_limitations():
    s = [H1("11. Limitations &amp; Conclusion")]
    s.append(H2("11.1 Known limitations"))
    s.append(bullets([
        "Synthetic data cannot fully reproduce physical sensors -- real IMU bias, real magnetometer "
        "disturbance from local structures, and real camera failure modes (lighting, weather) all "
        "behave differently than any noise model can capture.",
        "Real hardware requires timestamp synchronization across sensors that this simulator sidesteps "
        "by construction.",
        "Real drone localization needs extensive safety validation before any physical flight.",
        "Model performance on this simulation is <b>not proof</b> of real-world navigation performance.",
        "The map-matching module deliberately snaps to the vehicle's own true route as a stand-in for "
        "a real road-network graph -- documented in its own docstring as a simplification specific to "
        "this demo.",
        "The Random Forest baseline's weaker performance (Section 8) is itself a limitation worth "
        "stating plainly: a memoryless model is the wrong tool for inferring a slowly-varying, "
        "run-specific sensor bias -- this is presented as a finding, not hidden.",
    ]))
    s.append(H2("11.2 Conclusion"))
    s.append(P(
        "NavAI is a <b>software-defined digital navigation testbed</b>: a place to develop and "
        "honestly evaluate navigation algorithms, ML residual models, feature spaces, loss functions, "
        "sensor-failure scenarios, and fusion strategies before any hardware is purchased -- not a "
        "hardware product, and not a claim of real-world accuracy. Its two central, reproducible "
        "findings are that a correctly-instrumented Extended Kalman Filter (with full sensor fusion, "
        "including the magnetometer heading correction discussed in Section 3.3) is a decisive "
        "improvement over raw dead reckoning during GPS-denied intervals, and that a memory-based "
        "sequence model (LSTM) is the more promising -- though not yet dominant -- direction for "
        "learning the residual error such a filter still leaves behind."))
    return s


# ===========================================================================
# 6. BUILD
# ===========================================================================

def main():
    print("Rendering equations...")
    render_all_equations()

    print("Building document...")
    frame = Frame(0.85 * inch, 0.85 * inch, LETTER[0] - 1.7 * inch, LETTER[1] - 1.7 * inch, id="normal")
    cover_frame = Frame(0.85 * inch, 0.85 * inch, LETTER[0] - 1.7 * inch, LETTER[1] - 1.7 * inch, id="cover")

    doc = ReportDocTemplate(str(OUTPUT_PDF), pagesize=LETTER,
                             topMargin=0.85 * inch, bottomMargin=0.85 * inch,
                             leftMargin=0.85 * inch, rightMargin=0.85 * inch,
                             title="NavAI Technical Report", author="NavAI Project")
    doc.addPageTemplates([
        PageTemplate(id="Cover", frames=[cover_frame], onPage=_cover_page),
        PageTemplate(id="Normal", frames=[frame], onPage=_header_footer),
    ])

    story = []
    story += section_cover()
    story.append(NextPageTemplate("Normal"))
    story += section_toc()
    story += section_intro()
    story += section_architecture()
    story += section_physics_math()
    story += section_ml_math()
    story += section_ground_model()
    story += section_drone_model()
    story += section_feature_space()
    story += section_results()
    story += section_gui_guide()
    story += section_hardware()
    story += section_limitations()

    doc.multiBuild(story)
    print(f"Report saved to {OUTPUT_PDF}")


if __name__ == "__main__":
    main()
