"""
Small matplotlib-in-Tkinter chart widgets shared by the Ground and Drone
tabs: a live 2D trajectory comparison plot, a training loss curve, and a
1D signal-vs-time plot (used for the drone's altitude-vs-time view).
"""

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure


class ScrollableFrame(ttk.Frame):
    """
    A vertically-scrollable container. Tkinter's grid/pack managers clip
    content that doesn't fit the window instead of shrinking it, so every
    tab builds its widgets inside `.interior` (not the tab frame itself) --
    that keeps controls, charts, and tables all reachable by scrolling even
    on a smaller screen, instead of silently cutting off the bottom rows.
    """

    def __init__(self, parent):
        super().__init__(parent)
        canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.interior = ttk.Frame(canvas)
        window_id = canvas.create_window((0, 0), window=self.interior, anchor="nw")

        def on_interior_configure(_event):
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(event):
            canvas.itemconfigure(window_id, width=event.width)

        self.interior.bind("<Configure>", on_interior_configure)
        canvas.bind("<Configure>", on_canvas_configure)

        def on_mousewheel(event):
            canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

        canvas.bind("<Enter>", lambda _e: canvas.bind_all("<MouseWheel>", on_mousewheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))


class TrajectoryChart:
    """Ground Truth vs EKF vs AI-Corrected 2D trajectory, with a GPS-lost marker."""

    def __init__(self, parent, title="Trajectory"):
        self.figure = Figure(figsize=(5, 4.2), dpi=90)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title(title)
        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        (self.true_line,) = self.ax.plot([], [], label="Ground Truth", linewidth=2)
        (self.ekf_line,) = self.ax.plot([], [], label="EKF", linestyle="--")
        (self.ai_line,) = self.ax.plot([], [], label="AI Corrected", linestyle="-.")
        self.gps_lost_scatter = self.ax.scatter([], [], marker="x", color="red",
                                                  s=40, label="GPS Lost", zorder=5)
        self.ax.legend(loc="upper left", fontsize=8)

    def update(self, true_xy, ekf_xy, ai_xy, gps_lost_xy=None):
        tx, ty = true_xy
        ex, ey = ekf_xy
        ax_, ay_ = ai_xy

        self.true_line.set_data(tx, ty)
        self.ekf_line.set_data(ex, ey)
        self.ai_line.set_data(ax_, ay_)

        if gps_lost_xy is not None and len(gps_lost_xy[0]) > 0:
            self.gps_lost_scatter.set_offsets(list(zip(*gps_lost_xy)))
        else:
            self.gps_lost_scatter.set_offsets([[None, None]] if False else [])

        all_x = list(tx) + list(ex) + list(ax_)
        all_y = list(ty) + list(ey) + list(ay_)
        if all_x:
            pad = 5
            self.ax.set_xlim(min(all_x) - pad, max(all_x) + pad)
            self.ax.set_ylim(min(all_y) - pad, max(all_y) + pad)
        self.canvas.draw_idle()

    def reset(self):
        self.update(([], []), ([], []), ([], []))


class LossChart:
    """Training / validation loss vs epoch."""

    def __init__(self, parent, title="Training Loss"):
        self.figure = Figure(figsize=(5, 2.6), dpi=90)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title(title)
        self.ax.set_xlabel("Epoch")
        self.ax.set_ylabel("Loss")
        self.ax.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        (self.train_line,) = self.ax.plot([], [], label="Training Loss")
        (self.val_line,) = self.ax.plot([], [], label="Validation Loss")
        self.ax.legend(loc="upper right", fontsize=8)

    def update(self, epochs, train_losses, val_losses):
        self.train_line.set_data(epochs, train_losses)
        self.val_line.set_data(epochs, val_losses)
        if epochs:
            self.ax.set_xlim(1, max(epochs))
            all_losses = list(train_losses) + list(val_losses)
            self.ax.set_ylim(0, max(all_losses) * 1.1 + 1e-6)
        self.canvas.draw_idle()

    def reset(self):
        self.update([], [], [])


class TimeSeriesChart:
    """Generic single-signal-vs-time plot (used for drone altitude vs time)."""

    def __init__(self, parent, title="Signal", ylabel="Value"):
        self.figure = Figure(figsize=(5, 2.6), dpi=90)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_title(title)
        self.ax.set_xlabel("Time (s)")
        self.ax.set_ylabel(ylabel)
        self.ax.grid(True, alpha=0.3)

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        (self.true_line,) = self.ax.plot([], [], label="Ground Truth", linewidth=2)
        (self.ekf_line,) = self.ax.plot([], [], label="EKF", linestyle="--")
        (self.ai_line,) = self.ax.plot([], [], label="AI Corrected", linestyle="-.")
        self.ax.legend(loc="upper left", fontsize=8)

    def update(self, t, true_vals, ekf_vals, ai_vals):
        self.true_line.set_data(t, true_vals)
        self.ekf_line.set_data(t, ekf_vals)
        self.ai_line.set_data(t, ai_vals)
        if len(t) > 1:
            self.ax.set_xlim(min(t), max(t))
            all_v = list(true_vals) + list(ekf_vals) + list(ai_vals)
            if all_v:
                self.ax.set_ylim(min(all_v) - 1, max(all_v) + 1)
        self.canvas.draw_idle()

    def reset(self):
        self.update([], [], [], [])
