"""
============================================================================
CPSE Bond Monitor — db.py: SQLite Persistence & Rating Drift Tracking
============================================================================

Purpose
-------
Lightweight local SQLite store for two things:

1. `metrics_history` — one row per (ticker, fiscal_period_end) snapshot of
   the computed ratios/Z-Score/predicted risk, written every time app.py
   runs. This is what lets Tab 1's "Rating Drift & Audit Trail" show how
   a CPSE's numbers have moved across runs, not just its current state.

2. `predictions_log` — one row per model prediction actually shown to a
   user, timestamped. Distinct from metrics_history because the same
   underlying financial snapshot can produce different model predictions
   over time (e.g. if the model is retrained), so this is the audit trail
   of "what did we tell the user, and when."

Design notes
------------
* Uses the stdlib `sqlite3` module only — no extra dependency.
* All write functions are wrapped in try/except and return a bool success
  flag rather than raising, so a database hiccup never crashes the
  Streamlit app — logging is best-effort, not load-bearing.
* Connections are opened per-call (`with sqlite3.connect(...) as conn`)
  rather than held open, since Streamlit reruns the whole script on every
  interaction — a long-lived connection would leak across reruns.
* `db_path` defaults to a local file next to this module. Override it in
  tests via the `db_path` parameter so tests never touch the real
  database.
============================================================================
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from typing import Optional

DEFAULT_DB_PATH = "cpse_bond_monitor.db"


# ============================================================================
# CONNECTION / SCHEMA
# ============================================================================

@contextmanager
def get_connection(db_path: str = DEFAULT_DB_PATH):
    """Context manager yielding a sqlite3 connection with row access by name."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> bool:
    """
    Create both tables if they don't already exist. Idempotent — safe to
    call on every app startup. Returns True on success, False on failure
    (never raises).
    """
    try:
        with get_connection(db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS metrics_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT,
                    company TEXT,
                    fiscal_period_end TEXT,
                    total_assets REAL,
                    total_liabilities REAL,
                    debt_ratio REAL,
                    roa REAL,
                    z_score REAL,
                    predicted_risk TEXT,
                    timestamp TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS predictions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT,
                    company TEXT,
                    predicted_risk TEXT,
                    confidence REAL,
                    z_score REAL,
                    z_zone TEXT,
                    model_accuracy REAL,
                    timestamp TEXT NOT NULL
                )
            """)
            # Helpful indexes for the drift-over-time queries Tab 1 runs.
            conn.execute("CREATE INDEX IF NOT EXISTS idx_metrics_ticker ON metrics_history(ticker)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_predictions_ticker ON predictions_log(ticker)")
            conn.commit()
        return True
    except sqlite3.Error:
        return False


# ============================================================================
# WRITE FUNCTIONS
# ============================================================================

def log_metrics_snapshot(
    ticker: Optional[str],
    company: str,
    fiscal_period_end: Optional[str],
    total_assets: Optional[float],
    total_liabilities: Optional[float],
    debt_ratio: Optional[float],
    roa: Optional[float],
    z_score: Optional[float],
    predicted_risk: Optional[str],
    db_path: str = DEFAULT_DB_PATH,
) -> bool:
    """Insert one row into metrics_history. Returns True on success."""
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO metrics_history
                    (ticker, company, fiscal_period_end, total_assets,
                     total_liabilities, debt_ratio, roa, z_score,
                     predicted_risk, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, company, fiscal_period_end, total_assets,
                    total_liabilities, debt_ratio, roa, z_score,
                    predicted_risk, _now_iso(),
                ),
            )
            conn.commit()
        return True
    except sqlite3.Error:
        return False


def log_prediction(
    ticker: Optional[str],
    company: str,
    predicted_risk: Optional[str],
    confidence: Optional[float],
    z_score: Optional[float],
    z_zone: Optional[str],
    model_accuracy: Optional[float],
    db_path: str = DEFAULT_DB_PATH,
) -> bool:
    """Insert one row into predictions_log. Returns True on success."""
    try:
        with get_connection(db_path) as conn:
            conn.execute(
                """
                INSERT INTO predictions_log
                    (ticker, company, predicted_risk, confidence, z_score,
                     z_zone, model_accuracy, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticker, company, predicted_risk, confidence, z_score,
                    z_zone, model_accuracy, _now_iso(),
                ),
            )
            conn.commit()
        return True
    except sqlite3.Error:
        return False


# ============================================================================
# READ FUNCTIONS
# ============================================================================

def get_metrics_history(company: str, limit: int = 50, db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """Return metrics_history rows for a company, most recent first."""
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM metrics_history
                WHERE company = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (company, limit),
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


def get_predictions_log(company: str, limit: int = 50, db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """Return predictions_log rows for a company, most recent first."""
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT * FROM predictions_log
                WHERE company = ?
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (company, limit),
            ).fetchall()
            return [dict(r) for r in rows]
    except sqlite3.Error:
        return []


def get_rating_drift(company: str, db_path: str = DEFAULT_DB_PATH) -> list[dict]:
    """
    Return (timestamp, predicted_risk, z_score) tuples for a company across
    all logged predictions, oldest first — the raw series Tab 1 plots as
    "Rating Drift". Distinct rows only where risk or Z-Score actually
    changed from the prior logged run, so a flat line of unchanged runs
    doesn't clutter the chart with duplicate points.
    """
    try:
        with get_connection(db_path) as conn:
            rows = conn.execute(
                """
                SELECT timestamp, predicted_risk, z_score, confidence
                FROM predictions_log
                WHERE company = ?
                ORDER BY timestamp ASC
                """,
                (company,),
            ).fetchall()
        rows = [dict(r) for r in rows]
        deduped = []
        last_key = None
        for r in rows:
            key = (r["predicted_risk"], round(r["z_score"], 2) if r["z_score"] is not None else None)
            if key != last_key:
                deduped.append(r)
                last_key = key
        return deduped
    except sqlite3.Error:
        return []


def clear_all(db_path: str = DEFAULT_DB_PATH) -> bool:
    """Delete all rows from both tables (schema stays). Used by tests."""
    try:
        with get_connection(db_path) as conn:
            conn.execute("DELETE FROM metrics_history")
            conn.execute("DELETE FROM predictions_log")
            conn.commit()
        return True
    except sqlite3.Error:
        return False


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())
