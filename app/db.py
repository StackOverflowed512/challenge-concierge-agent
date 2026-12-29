"""SQLite data layer for the challenge portal."""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from . import config

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS participants (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name       TEXT NOT NULL,
    email           TEXT NOT NULL UNIQUE COLLATE NOCASE,
    age             INTEGER NOT NULL CHECK (age > 0 AND age < 120),
    country         TEXT NOT NULL DEFAULT '',
    category        TEXT NOT NULL,
    project_stage   TEXT NOT NULL,
    consent_privacy INTEGER NOT NULL DEFAULT 1,
    created_at      TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS teams (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    category    TEXT NOT NULL,
    lead_id     INTEGER NOT NULL REFERENCES participants(id),
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS team_members (
    team_id        INTEGER NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
    participant_id INTEGER NOT NULL REFERENCES participants(id) ON DELETE CASCADE,
    role           TEXT NOT NULL DEFAULT 'member',
    joined_at      TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (team_id, participant_id)
);

CREATE TABLE IF NOT EXISTS submissions (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    participant_id    INTEGER NOT NULL REFERENCES participants(id),
    team_id           INTEGER REFERENCES teams(id),
    title             TEXT NOT NULL,
    category          TEXT NOT NULL,
    problem_statement TEXT NOT NULL DEFAULT '',
    target_users      TEXT NOT NULL DEFAULT '',
    impact_metric     TEXT NOT NULL DEFAULT '',
    business_model    TEXT NOT NULL DEFAULT '',
    prototype_url     TEXT NOT NULL DEFAULT '',
    pitch_deck_url    TEXT NOT NULL DEFAULT '',
    demo_video_url    TEXT NOT NULL DEFAULT '',
    status            TEXT NOT NULL DEFAULT 'draft',   -- draft | final | withdrawn
    stage             TEXT NOT NULL DEFAULT 'submitted',
    created_at        TEXT NOT NULL DEFAULT (datetime('now')),
    finalized_at      TEXT
);

CREATE TABLE IF NOT EXISTS scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    submission_id   INTEGER NOT NULL REFERENCES submissions(id) ON DELETE CASCADE,
    juror           TEXT NOT NULL,
    round           TEXT NOT NULL DEFAULT 'initial',
    impact          INTEGER NOT NULL CHECK (impact BETWEEN 0 AND 10),
    technical       INTEGER NOT NULL CHECK (technical BETWEEN 0 AND 10),
    business        INTEGER NOT NULL CHECK (business BETWEEN 0 AND 10),
    comment         TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (submission_id, juror, round)
);

CREATE TABLE IF NOT EXISTS workflows (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    requirement TEXT NOT NULL DEFAULT '',
    role        TEXT NOT NULL DEFAULT 'participant',
    spec        TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT NOT NULL DEFAULT '',
    event       TEXT NOT NULL,
    detail      TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

_lock = threading.RLock()
_db_path: Path = config.APP_DB_PATH


def set_db_path(path: Path | str) -> None:
    """Point the data layer at another database file (used by tests)."""
    global _db_path
    _db_path = Path(path)
    init_db()


def get_db_path() -> Path:
    return _db_path


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path, check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    with _lock:
        conn = _connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


def init_db() -> None:
    _db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_conn() as conn:
        conn.executescript(SCHEMA)


def row_to_dict(row: sqlite3.Row | None) -> dict | None:
    return dict(row) if row is not None else None
