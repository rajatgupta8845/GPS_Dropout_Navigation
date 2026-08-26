"""
NavAI entry point. Launches the Tkinter GUI (Ground Navigation + Drone
Navigation tabs). This is the only file you need to run to use the app:

    python main.py
"""

import tkinter as tk
from tkinter import messagebox

import database
from gui.app import NavAIApp


def main():
    database.init_db()
    root = tk.Tk()
    try:
        NavAIApp(root)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("NavAI failed to start", str(exc))
        raise


if __name__ == "__main__":
    main()
