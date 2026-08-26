"""
Ground Navigation tab.

Runs a genuine, step-by-step simulation: at every tick it advances one
simulated IMU sample, updates a real EKFGround instance, feeds a rolling
window of engineered features into the trained LSTM (if loaded) to get a
residual correction, and plots Ground Truth vs EKF vs AI-Corrected. The
"Trigger GPS Loss" / "Restore GPS" buttons manipulate GPS availability for
ticks from now on, so you can watch the EKF and the AI-corrected trajectory
diverge from the (still-visible, since we generated it) ground truth line
and then snap back when GPS returns.
"""

import queue
import threading
import tkinter as tk
from collections import deque
from tkinter import ttk, messagebox

import numpy as np
import pandas as pd
import joblib
import torch

import config
import database
from simulation.ground_simulator import simulate_ground_run, generate_ground_dataset
from navigation.ekf import EKFGround
from navigation.uncertainty import combined_confidence
from ml.feature_engineering import build_ground_features, ROLLING_WINDOW
from ml.datasets import (train_val_test_split_by_run, make_flat_arrays, make_sequences,
                          fit_sequence_scaler, apply_sequence_scaler)
from ml.ground_model import build_random_forest, GroundResidualLSTM
from ml.training import train_random_forest_model, train_lstm_model
from ml.evaluation import compute_position_metrics, improvement_percent, feature_importance
from gui.charts import TrajectoryChart, LossChart, ScrollableFrame


class LiveGroundSimulator:
    """Steps through one precomputed run, one sample at a time, with a real EKF + optional ML correction."""

    def __init__(self, run_df: pd.DataFrame, lstm_model=None, scaler=None,
                 feature_cols=None, sequence_length=config.SEQUENCE_LENGTH):
        self.run_df = run_df.reset_index(drop=True)
        self.n = len(self.run_df)
        self.lstm_model = lstm_model
        self.scaler = scaler
        self.feature_cols = feature_cols or config.GROUND_ENGINEERED_FEATURE_COLUMNS
        self.sequence_length = sequence_length

        self.index = 0
        self.manual_gps_forced_off = False

        r0 = self.run_df.iloc[0]
        self.ekf = EKFGround(x0=r0["true_x"], y0=r0["true_y"],
                              heading0=r0["true_heading"], speed0=r0["true_speed"])

        self.accel_mag_window = deque(maxlen=ROLLING_WINDOW)
        self.gyro_mag_window = deque(maxlen=ROLLING_WINDOW)
        self.gps_dropout_duration = 0.0
        self.estimated_distance = 0.0
        self.prev_speed = 0.0
        self.prev_heading = r0["true_heading"]

        self.feature_buffer = deque(maxlen=sequence_length)

        self.true_xs, self.true_ys = [], []
        self.ekf_xs, self.ekf_ys = [], []
        self.ai_xs, self.ai_ys = [], []
        self.gps_lost_xs, self.gps_lost_ys = [], []

        self.last_gps_available = True
        self.last_confidence = 100.0
        self.last_ekf_error = 0.0
        self.last_ai_error = 0.0
        self.last_speed = r0["true_speed"]
        self.last_heading = r0["true_heading"]
        self.last_motion_state = r0["motion_state"]
        self.last_road_type = r0["road_type"]

    def finished(self) -> bool:
        return self.index >= self.n

    def step(self):
        i = self.index
        row = self.run_df.iloc[i]
        dt = config.DT

        natural_available = bool(row["gps_available"])
        available = natural_available and not self.manual_gps_forced_off

        state = self.ekf.predict(row["gyro_z"], row["accel_x"], dt)
        mag_heading = np.arctan2(row["mag_y"], row["mag_x"])
        heading_noise_std = max(0.05, 0.06 * row["sensor_noise_level"])
        state = self.ekf.update_heading(mag_heading, heading_noise_std)
        if available and not np.isnan(row["gps_x"]):
            state = self.ekf.update_gps(row["gps_x"], row["gps_y"], row["gps_accuracy"])

        self.gps_dropout_duration = 0.0 if available else self.gps_dropout_duration + dt

        ekf_x, ekf_y, ekf_heading, ekf_speed = state

        acc_mag = np.sqrt(row["accel_x"] ** 2 + row["accel_y"] ** 2 + row["accel_z"] ** 2)
        gyro_mag = np.sqrt(row["gyro_x"] ** 2 + row["gyro_y"] ** 2 + row["gyro_z"] ** 2)
        self.accel_mag_window.append(acc_mag)
        self.gyro_mag_window.append(gyro_mag)

        speed_change = ekf_speed - self.prev_speed
        heading_change = ekf_heading - self.prev_heading
        self.prev_speed, self.prev_heading = ekf_speed, ekf_heading
        self.estimated_distance += row["speed_sensor"] * dt

        motion_encoded = (config.MOTION_STATES.index(row["motion_state"])
                           if row["motion_state"] in config.MOTION_STATES else -1)
        road_encoded = (config.ROAD_TYPES.index(row["road_type"])
                         if row["road_type"] in config.ROAD_TYPES else -1)

        feature_dict = {
            "accel_x": row["accel_x"], "accel_y": row["accel_y"], "accel_z": row["accel_z"],
            "gyro_x": row["gyro_x"], "gyro_y": row["gyro_y"], "gyro_z": row["gyro_z"],
            "mag_x": row["mag_x"], "mag_y": row["mag_y"], "mag_z": row["mag_z"],
            "speed_sensor": row["speed_sensor"], "heading_est": ekf_heading, "delta_time": dt,
            "acceleration_magnitude": acc_mag, "gyro_magnitude": gyro_mag,
            "magnetic_magnitude": np.sqrt(row["mag_x"] ** 2 + row["mag_y"] ** 2 + row["mag_z"] ** 2),
            "rolling_accel_mean": float(np.mean(self.accel_mag_window)),
            "rolling_accel_std": float(np.std(self.accel_mag_window)) if len(self.accel_mag_window) > 1 else 0.0,
            "rolling_gyro_mean": float(np.mean(self.gyro_mag_window)),
            "rolling_gyro_std": float(np.std(self.gyro_mag_window)) if len(self.gyro_mag_window) > 1 else 0.0,
            "speed_change": speed_change, "heading_change": heading_change,
            "estimated_distance": self.estimated_distance,
            "gps_age": self.gps_dropout_duration, "gps_dropout_duration": self.gps_dropout_duration,
            "sensor_noise_level": row["sensor_noise_level"],
            "motion_state_encoded": motion_encoded, "road_type_encoded": road_encoded,
        }
        self.feature_buffer.append([feature_dict[c] for c in self.feature_cols])

        ai_x, ai_y = ekf_x, ekf_y
        if self.lstm_model is not None and len(self.feature_buffer) == self.sequence_length:
            window = np.array(self.feature_buffer, dtype=float)[None, :, :]
            if self.scaler is not None:
                window = apply_sequence_scaler(window, self.scaler)
            with torch.no_grad():
                pred_seq = self.lstm_model(torch.tensor(window, dtype=torch.float32)).numpy()
            dx, dy = pred_seq[0, -1, :]
            ai_x, ai_y = ekf_x + float(dx), ekf_y + float(dy)

        confidence = combined_confidence(self.ekf.position_uncertainty(), self.gps_dropout_duration)

        self.true_xs.append(row["true_x"]); self.true_ys.append(row["true_y"])
        self.ekf_xs.append(ekf_x); self.ekf_ys.append(ekf_y)
        self.ai_xs.append(ai_x); self.ai_ys.append(ai_y)
        if not available:
            self.gps_lost_xs.append(row["true_x"]); self.gps_lost_ys.append(row["true_y"])

        self.last_gps_available = available
        self.last_confidence = confidence
        self.last_ekf_error = float(np.hypot(ekf_x - row["true_x"], ekf_y - row["true_y"]))
        self.last_ai_error = float(np.hypot(ai_x - row["true_x"], ai_y - row["true_y"]))
        self.last_speed = ekf_speed
        self.last_heading = ekf_heading
        self.last_motion_state = row["motion_state"]
        self.last_road_type = row["road_type"]

        self.index += 1


class GroundTab(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent)
        self.raw_df = None
        self.feature_df = None
        self.rf_model = None
        self.lstm_model = None
        self.scaler = None
        self.live = None
        self.after_id = None
        self.msg_queue = queue.Queue()

        self._build_ui()
        self._try_autoload_models()
        self.after(150, self._poll_queue)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        scroll = ScrollableFrame(self)
        scroll.pack(fill=tk.BOTH, expand=True)
        interior = scroll.interior

        controls = ttk.LabelFrame(interior, text="Controls")
        controls.grid(row=0, column=0, columnspan=2, sticky="ew", padx=6, pady=4)
        buttons = [
            ("Generate Demo Dataset", self.on_generate_dataset),
            ("Train Model", self.on_train_model),
            ("Load Model", self.on_load_model),
            ("Start Simulation", self.on_start_simulation),
            ("Pause", self.on_pause),
            ("Reset", self.on_reset),
            ("Trigger GPS Loss", self.on_trigger_gps_loss),
            ("Restore GPS", self.on_restore_gps),
        ]
        for i, (text, cmd) in enumerate(buttons):
            ttk.Button(controls, text=text, command=cmd).grid(row=0, column=i, padx=3, pady=4)

        sliders = ttk.LabelFrame(interior, text="Settings")
        sliders.grid(row=1, column=1, sticky="nsew", padx=6, pady=4)
        self.gps_outage_var = tk.DoubleVar(value=20.0)
        self.imu_noise_var = tk.DoubleVar(value=1.0)
        self.gps_noise_var = tk.DoubleVar(value=1.0)
        self.speed_var = tk.DoubleVar(value=1.0)
        self.bias_var = tk.DoubleVar(value=1.0)
        self.sim_speed_var = tk.DoubleVar(value=1.0)
        self._add_slider(sliders, "GPS outage duration (s)", self.gps_outage_var, 5, 60, 0)
        self._add_slider(sliders, "IMU noise multiplier", self.imu_noise_var, 0.2, 3.0, 1)
        self._add_slider(sliders, "GPS noise multiplier", self.gps_noise_var, 0.2, 3.0, 2)
        self._add_slider(sliders, "Vehicle speed multiplier", self.speed_var, 0.5, 2.0, 3)
        self._add_slider(sliders, "Sensor bias multiplier", self.bias_var, 0.0, 3.0, 4)
        self._add_slider(sliders, "Simulation speed (x)", self.sim_speed_var, 0.5, 5.0, 5)

        chart_frame = ttk.LabelFrame(interior, text="Live Trajectory")
        chart_frame.grid(row=1, column=0, sticky="nsew", padx=6, pady=4)
        self.trajectory_chart = TrajectoryChart(chart_frame, "Ground Navigation")

        status = ttk.LabelFrame(interior, text="Navigation State")
        status.grid(row=2, column=0, sticky="nsew", padx=6, pady=4)
        self.status_labels = {}
        fields = ["X", "Y", "Speed", "Heading", "GPS Status", "Mode", "Motion State",
                   "EKF Error", "AI Error", "Confidence"]
        for i, field in enumerate(fields):
            ttk.Label(status, text=f"{field}:").grid(row=i // 2, column=(i % 2) * 2, sticky="w", padx=4, pady=2)
            lbl = ttk.Label(status, text="--", font=("Segoe UI", 9, "bold"))
            lbl.grid(row=i // 2, column=(i % 2) * 2 + 1, sticky="w", padx=4, pady=2)
            self.status_labels[field] = lbl

        training = ttk.LabelFrame(interior, text="Training")
        training.grid(row=2, column=1, sticky="nsew", padx=6, pady=4)
        self.epoch_var = tk.StringVar(value="Epoch: --/--")
        self.train_loss_var = tk.StringVar(value="Train Loss: --")
        self.val_loss_var = tk.StringVar(value="Val Loss: --")
        self.best_val_var = tk.StringVar(value="Best Val Loss: --")
        self.lr_var = tk.StringVar(value="Learning Rate: --")
        self.patience_var = tk.StringVar(value="Early Stopping Counter: --")
        for i, var in enumerate([self.epoch_var, self.train_loss_var, self.val_loss_var,
                                  self.best_val_var, self.lr_var, self.patience_var]):
            ttk.Label(training, textvariable=var).grid(row=i, column=0, sticky="w", padx=4, pady=1)
        loss_chart_frame = ttk.Frame(training)
        loss_chart_frame.grid(row=6, column=0, sticky="nsew", padx=2, pady=2)
        training.rowconfigure(6, weight=1)
        training.columnconfigure(0, weight=1)
        self.loss_chart = LossChart(loss_chart_frame, "Ground LSTM Loss")
        self._loss_epochs, self._loss_train, self._loss_val = [], [], []

        bottom = ttk.Notebook(interior)
        bottom.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=6, pady=4)
        interior.rowconfigure(3, minsize=260)

        feature_frame = ttk.Frame(bottom)
        bottom.add(feature_frame, text="Feature-Space Viewer")
        columns = ("feature", "mean", "std", "min", "max", "corr")
        self.feature_tree = ttk.Treeview(feature_frame, columns=columns, show="headings", height=8)
        for c, w in zip(columns, (160, 80, 80, 80, 80, 100)):
            self.feature_tree.heading(c, text=c.capitalize())
            self.feature_tree.column(c, width=w, anchor="center")
        self.feature_tree.pack(fill=tk.BOTH, expand=True)

        history_frame = ttk.Frame(bottom)
        bottom.add(history_frame, text="Run History")
        hist_columns = ("run_id", "start_time", "model", "baseline_rmse", "ml_rmse", "improvement_percent")
        self.history_tree = ttk.Treeview(history_frame, columns=hist_columns, show="headings", height=8)
        for c, w in zip(hist_columns, (60, 150, 100, 100, 100, 120)):
            self.history_tree.heading(c, text=c.replace("_", " ").title())
            self.history_tree.column(c, width=w, anchor="center")
        self.history_tree.pack(fill=tk.BOTH, expand=True)
        ttk.Button(history_frame, text="Refresh", command=self.refresh_history).pack(pady=4)

        self.gps_indicator = tk.Label(interior, text="GPS AVAILABLE", bg="#2e7d32", fg="white",
                                       font=("Segoe UI", 12, "bold"), width=20)
        self.gps_indicator.grid(row=0, column=2, rowspan=1, padx=6, pady=4)

        self.status_bar = ttk.Label(interior, text="Ready.", relief="sunken", anchor="w")
        self.status_bar.grid(row=4, column=0, columnspan=2, sticky="ew", padx=6, pady=(0, 4))

        interior.rowconfigure(1, minsize=320)
        interior.rowconfigure(2, minsize=220)
        interior.columnconfigure(0, weight=2)
        interior.columnconfigure(1, weight=1)

        self.refresh_history()

    def _add_slider(self, parent, label, var, lo, hi, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=4, pady=2)
        ttk.Scale(parent, from_=lo, to=hi, variable=var, orient="horizontal", length=160).grid(
            row=row, column=1, sticky="ew", padx=4, pady=2)

    def _set_status(self, text: str):
        self.status_bar.config(text=text)

    # ------------------------------------------------------------- actions
    def _try_autoload_models(self):
        try:
            if config.GROUND_DATA_PATH.exists():
                self.raw_df = pd.read_csv(config.GROUND_DATA_PATH)
            self._load_models_from_disk()
        except Exception:
            pass

    def _load_models_from_disk(self):
        if config.GROUND_RF_MODEL_PATH.exists():
            self.rf_model = joblib.load(config.GROUND_RF_MODEL_PATH)
        if config.GROUND_SCALER_PATH.exists():
            self.scaler = joblib.load(config.GROUND_SCALER_PATH)
        if config.GROUND_LSTM_MODEL_PATH.exists():
            model = GroundResidualLSTM(input_size=len(config.GROUND_ENGINEERED_FEATURE_COLUMNS))
            model.load_state_dict(torch.load(config.GROUND_LSTM_MODEL_PATH, map_location="cpu"))
            model.eval()
            self.lstm_model = model

    def on_generate_dataset(self):
        self._set_status("Generating ground dataset...")

        def worker():
            try:
                df = generate_ground_dataset()
                df.to_csv(config.GROUND_DATA_PATH, index=False)
                self.msg_queue.put(("dataset_ready", df))
            except Exception as exc:
                self.msg_queue.put(("error", f"Dataset generation failed: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def on_train_model(self):
        if self.raw_df is None:
            messagebox.showwarning("No dataset", "Generate or load a dataset first.")
            return
        self._set_status("Training ground models (Random Forest + LSTM)...")
        self._loss_epochs, self._loss_train, self._loss_val = [], [], []

        def progress_callback(epoch, train_loss, val_loss, best_val_loss, lr, patience_counter, **_):
            self.msg_queue.put(("epoch", dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
            best_val_loss=best_val_loss, lr=lr,
            patience_counter=patience_counter)))

        def worker():
            try:
                feature_df = build_ground_features(self.raw_df)
                train_df, val_df, test_df = train_val_test_split_by_run(feature_df)
                fcols, tcols = config.GROUND_ENGINEERED_FEATURE_COLUMNS, config.GROUND_TARGET_COLUMNS

                Xtr, ytr = make_flat_arrays(train_df, fcols, tcols)
                rf_model = build_random_forest()
                train_random_forest_model(rf_model, Xtr, ytr)
                joblib.dump(rf_model, config.GROUND_RF_MODEL_PATH)

                Xtr_seq, ytr_seq, _ = make_sequences(train_df, fcols, tcols)
                Xval_seq, yval_seq, _ = make_sequences(val_df, fcols, tcols)
                Xte_seq, yte_seq, meta_te = make_sequences(test_df, fcols, tcols)
                scaler = fit_sequence_scaler(Xtr_seq)
                joblib.dump(scaler, config.GROUND_SCALER_PATH)
                Xtr_seq_s = apply_sequence_scaler(Xtr_seq, scaler)
                Xval_seq_s = apply_sequence_scaler(Xval_seq, scaler)
                Xte_seq_s = apply_sequence_scaler(Xte_seq, scaler)

                lstm_model = GroundResidualLSTM(input_size=len(fcols))
                lstm_model, history = train_lstm_model(
                    lstm_model, Xtr_seq_s, ytr_seq, Xval_seq_s, yval_seq, fcols,
                    is_drone=False, checkpoint_path=config.GROUND_LSTM_MODEL_PATH,
                    progress_callback=progress_callback)
                torch.save(lstm_model.state_dict(), config.GROUND_LSTM_MODEL_PATH)

                lstm_model.eval()
                with torch.no_grad():
                    pred_seq = lstm_model(torch.tensor(Xte_seq_s, dtype=torch.float32)).numpy()
                pred_last = pred_seq[:, -1, :]
                merged = meta_te.merge(test_df[["run_id", "timestamp", "ekf_x", "ekf_y", "true_x", "true_y"]],
                                        on=["run_id", "timestamp"], how="left")
                ekf_metrics = compute_position_metrics(merged["ekf_x"], merged["true_x"],
                                                         merged["ekf_y"], merged["true_y"])
                corrected_x = merged["ekf_x"].values + pred_last[:, 0]
                corrected_y = merged["ekf_y"].values + pred_last[:, 1]
                ml_metrics = compute_position_metrics(corrected_x, merged["true_x"], corrected_y, merged["true_y"])
                improvement = improvement_percent(ekf_metrics["rmse"], ml_metrics["rmse"])

                database.insert_run(
                    navigation_mode="ground", duration=float(merged["timestamp"].max() - merged["timestamp"].min()),
                    model="EKF+LSTM", gps_dropout_duration=float(test_df["gps_dropout_duration"].max()),
                    noise_level=float(test_df["sensor_noise_level"].mean()),
                    baseline_rmse=ekf_metrics["rmse"], ml_rmse=ml_metrics["rmse"],
                    improvement_percent=improvement, final_drift=ml_metrics["final_drift"],
                    notes="GUI training run")

                importances = feature_importance(rf_model, fcols)
                self.msg_queue.put(("training_done", {
                    "rf_model": rf_model, "lstm_model": lstm_model, "scaler": scaler,
                    "feature_df": feature_df, "importances": importances,
                    "ekf_rmse": ekf_metrics["rmse"], "ml_rmse": ml_metrics["rmse"],
                    "improvement": improvement,
                }))
            except Exception as exc:
                self.msg_queue.put(("error", f"Training failed: {exc}"))

        threading.Thread(target=worker, daemon=True).start()

    def on_load_model(self):
        try:
            self._load_models_from_disk()
            self._set_status("Models loaded from disk.")
            messagebox.showinfo("Models loaded", "Ground models loaded from the models/ directory.")
        except Exception as exc:
            messagebox.showerror("Load failed", str(exc))

    def on_start_simulation(self):
        if self.live is None or self.live.finished():
            if self.raw_df is None or self.raw_df.empty:
                messagebox.showwarning("No dataset", "Generate a dataset first (or one loads automatically once generated).")
                return
            n_steps = int(300 * self.speed_var.get())
            rng = np.random.default_rng()
            run_df = simulate_ground_run(rng, run_id=999, n_steps=max(100, n_steps))
            self.live = LiveGroundSimulator(run_df, lstm_model=self.lstm_model, scaler=self.scaler)
            self.trajectory_chart.reset()
        self._set_status("Simulation running.")
        self._schedule_tick()

    def _schedule_tick(self):
        interval_ms = max(15, int(100 / max(0.1, self.sim_speed_var.get())))
        self.after_id = self.after(interval_ms, self._tick)

    def _tick(self):
        if self.live is None or self.live.finished():
            self._set_status("Simulation complete.")
            return
        self.live.step()
        self._refresh_live_view()
        self._schedule_tick()

    def _refresh_live_view(self):
        live = self.live
        if live is None:
            return
        self.trajectory_chart.update(
            (live.true_xs, live.true_ys), (live.ekf_xs, live.ekf_ys), (live.ai_xs, live.ai_ys),
            (live.gps_lost_xs, live.gps_lost_ys))

        self.status_labels["X"].config(text=f"{live.ai_xs[-1]:.1f} m")
        self.status_labels["Y"].config(text=f"{live.ai_ys[-1]:.1f} m")
        self.status_labels["Speed"].config(text=f"{live.last_speed:.1f} m/s")
        self.status_labels["Heading"].config(text=f"{np.degrees(live.last_heading) % 360:.0f} deg")
        self.status_labels["GPS Status"].config(text="AVAILABLE" if live.last_gps_available else "DENIED")
        self.status_labels["Mode"].config(text="AI Fusion" if self.lstm_model else "EKF Only")
        self.status_labels["Motion State"].config(text=f"{live.last_motion_state} / {live.last_road_type}")
        self.status_labels["EKF Error"].config(text=f"{live.last_ekf_error:.2f} m")
        self.status_labels["AI Error"].config(text=f"{live.last_ai_error:.2f} m")
        self.status_labels["Confidence"].config(text=f"{live.last_confidence:.1f}%")

        if live.last_gps_available:
            self.gps_indicator.config(text="GPS AVAILABLE", bg="#2e7d32")
        else:
            self.gps_indicator.config(text="GPS DENIED", bg="#c62828")

    def on_pause(self):
        if self.after_id is not None:
            self.after_cancel(self.after_id)
            self.after_id = None
        self._set_status("Paused.")

    def on_reset(self):
        self.on_pause()
        self.live = None
        self.trajectory_chart.reset()
        for lbl in self.status_labels.values():
            lbl.config(text="--")
        self.gps_indicator.config(text="GPS AVAILABLE", bg="#2e7d32")
        self._set_status("Reset.")

    def on_trigger_gps_loss(self):
        if self.live is not None:
            self.live.manual_gps_forced_off = True
            self._set_status("GPS loss triggered manually.")

    def on_restore_gps(self):
        if self.live is not None:
            self.live.manual_gps_forced_off = False
            self._set_status("GPS restored.")

    def refresh_history(self):
        for item in self.history_tree.get_children():
            self.history_tree.delete(item)
        try:
            rows = database.fetch_runs(navigation_mode="ground", limit=20)
            for r in rows:
                self.history_tree.insert("", "end", values=(
                    r["run_id"], r["start_time"][:19], r["model"],
                    f"{r['baseline_rmse']:.2f}" if r["baseline_rmse"] is not None else "-",
                    f"{r['ml_rmse']:.2f}" if r["ml_rmse"] is not None else "-",
                    f"{r['improvement_percent']:.1f}%" if r["improvement_percent"] is not None else "-",
                ))
        except Exception:
            pass

    def _refresh_feature_viewer(self, feature_df: pd.DataFrame):
        for item in self.feature_tree.get_children():
            self.feature_tree.delete(item)
        target = feature_df["error_x"]
        for col in config.GROUND_ENGINEERED_FEATURE_COLUMNS:
            series = feature_df[col]
            corr = np.corrcoef(series, target)[0, 1] if series.std() > 0 else 0.0
            self.feature_tree.insert("", "end", values=(
                col, f"{series.mean():.3f}", f"{series.std():.3f}",
                f"{series.min():.3f}", f"{series.max():.3f}", f"{corr:.3f}"))

    # ---------------------------------------------------------------- poll
    def _poll_queue(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "dataset_ready":
                    self.raw_df = payload
                    self._set_status(f"Dataset ready: {len(payload)} rows, {payload['run_id'].nunique()} runs.")
                elif kind == "epoch":
                    p = payload
                    self.epoch_var.set(f"Epoch: {p['epoch']}/{config.EPOCHS}")
                    self.train_loss_var.set(f"Train Loss: {p['train_loss']:.4f}")
                    self.val_loss_var.set(f"Val Loss: {p['val_loss']:.4f}")
                    self.best_val_var.set(f"Best Val Loss: {p['best_val_loss']:.4f}")
                    self.lr_var.set(f"Learning Rate: {p['lr']:.6f}")
                    self.patience_var.set(f"Early Stopping Counter: {p['patience_counter']}")
                    self._loss_epochs.append(p["epoch"])
                    self._loss_train.append(p["train_loss"])
                    self._loss_val.append(p["val_loss"])
                    self.loss_chart.update(self._loss_epochs, self._loss_train, self._loss_val)
                elif kind == "training_done":
                    self.rf_model = payload["rf_model"]
                    self.lstm_model = payload["lstm_model"]
                    self.scaler = payload["scaler"]
                    self.feature_df = payload["feature_df"]
                    self._refresh_feature_viewer(self.feature_df)
                    self.refresh_history()
                    self._set_status(
                        f"Training complete. EKF RMSE={payload['ekf_rmse']:.2f}m, "
                        f"ML RMSE={payload['ml_rmse']:.2f}m, Improvement={payload['improvement']:.1f}%")
                elif kind == "error":
                    self._set_status(payload)
                    messagebox.showerror("Error", payload)
        except queue.Empty:
            pass
        self.after(150, self._poll_queue)
