"""
Top-level NavAI application window: a two-tab notebook (Ground Navigation,
Drone Navigation) inside a single Tkinter root window.
"""

import tkinter as tk
from tkinter import ttk

from gui.ground_tab import GroundTab
from gui.drone_tab import DroneTab


class NavAIApp(ttk.Frame):
    def __init__(self, root: tk.Tk):
        super().__init__(root)
        self.root = root
        root.title("NavAI — GPS-Denied Navigation Simulator")
        root.geometry("1280x860")
        self.pack(fill=tk.BOTH, expand=True)

        header = ttk.Label(self, text="NavAI — AI-Assisted GPS-Denied Navigation Simulator",
                            font=("Segoe UI", 14, "bold"))
        header.pack(pady=(6, 2))
        subheader = ttk.Label(
            self, text="Software-only simulation. No real vehicle or hardware is controlled.",
            font=("Segoe UI", 9, "italic"))
        subheader.pack(pady=(0, 6))

        notebook = ttk.Notebook(self)
        notebook.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        self.ground_tab = GroundTab(notebook)
        self.drone_tab = DroneTab(notebook)
        notebook.add(self.ground_tab, text="\U0001F697 Ground Navigation")
        notebook.add(self.drone_tab, text="\U0001F681 Drone Navigation")
