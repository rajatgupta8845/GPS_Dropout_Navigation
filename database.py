"""
SQLite run-history database.

Every simulation/evaluation run the GUI or scripts perform can be logged
here so results are reproducible and browsable later (see GUI "Simulation
Replay" panel). This is intentionally a thin wrapper around sqlite3 --
no ORM -- so it is easy to read top to bottom.
"""

import sqlite3
from datetime import datetime, timezone

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS simulation_run (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    navigation_mode TEXT NOT NULL,
    start_time TEXT NOT NULL,
    duration REAL,
    model TEXT,
    gps_dropout_duration REAL,
    noise_level REAL,
    baseline_rmse REAL,
    ml_rmse REAL,
    improvement_percent REAL,
    final_drift REAL,
    notes TEXT
);
"""


def get_connection(db_path=config.DATABASE_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path=config.DATABASE_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(SCHEMA)
        conn.commit()
    finally:
        conn.close()


def insert_run(navigation_mode: str, duration: float, model: str, gps_dropout_duration: float,
                noise_level: float, baseline_rmse: float, ml_rmse: float,
                improvement_percent: float, final_drift: float, notes: str = "",
                db_path=config.DATABASE_PATH) -> int:
    """Insert one completed simulation/evaluation run. Returns the new run_id."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """INSERT INTO simulation_run
               (navigation_mode, start_time, duration, model, gps_dropout_duration,
                noise_level, baseline_rmse, ml_rmse, improvement_percent, final_drift, notes)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (navigation_mode, datetime.now(timezone.utc).isoformat(), duration, model,
             gps_dropout_duration, noise_level, baseline_rmse, ml_rmse,
             improvement_percent, final_drift, notes),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def fetch_runs(navigation_mode: str = None, limit: int = 100, db_path=config.DATABASE_PATH):
    """Return recent runs (most recent first), optionally filtered by mode."""
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        if navigation_mode:
            rows = conn.execute(
                "SELECT * FROM simulation_run WHERE navigation_mode = ? ORDER BY run_id DESC LIMIT ?",
                (navigation_mode, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM simulation_run ORDER BY run_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def fetch_run(run_id: int, db_path=config.DATABASE_PATH):
    init_db(db_path)
    conn = get_connection(db_path)
    try:
        row = conn.execute("SELECT * FROM simulation_run WHERE run_id = ?", (run_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()
