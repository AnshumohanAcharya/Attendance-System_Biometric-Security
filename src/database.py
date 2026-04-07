"""
database.py — SQLite persistence layer for the Attendance System.

Tables
------
students            : Registered student identities (name, roll number, email).
embeddings          : 128-d dlib face embeddings stored as BLOBs (multiple per student).
attendance_sessions : Named open/close sessions (one per class period).
attendance          : Present/Absent records tied to a session.

View
----
student_attendance_summary : Cumulative present/absent counts and percentage per student.
"""

import os
import sqlite3
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Schema
# ─────────────────────────────────────────────────────────────────────────────

_CREATE_STUDENTS = """
CREATE TABLE IF NOT EXISTS students (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    roll_number TEXT,
    name        TEXT NOT NULL,
    email       TEXT,
    phone       TEXT,
    created_at  TEXT NOT NULL DEFAULT (datetime('now','localtime'))
);
"""

_CREATE_EMBEDDINGS = """
CREATE TABLE IF NOT EXISTS embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    embedding  BLOB    NOT NULL,
    FOREIGN KEY(student_id) REFERENCES students(id) ON DELETE CASCADE
);
"""

_CREATE_SESSIONS = """
CREATE TABLE IF NOT EXISTS attendance_sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    label        TEXT    NOT NULL UNIQUE,
    session_date TEXT    NOT NULL,
    started_at   TEXT    NOT NULL,
    ended_at     TEXT,
    is_active    INTEGER NOT NULL DEFAULT 1
);
"""

_CREATE_ATTENDANCE = """
CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    session_id INTEGER NOT NULL,
    date       TEXT    NOT NULL,
    time       TEXT    NOT NULL,
    status     TEXT    NOT NULL DEFAULT 'Present',
    UNIQUE(student_id, session_id),
    FOREIGN KEY(student_id) REFERENCES students(id),
    FOREIGN KEY(session_id) REFERENCES attendance_sessions(id)
);
"""

_CREATE_SUMMARY_VIEW = """
CREATE VIEW IF NOT EXISTS student_attendance_summary AS
WITH session_presence AS (
    SELECT  student_id,
            COUNT(DISTINCT session_id) AS sessions_present
    FROM    attendance
    WHERE   status = 'Present'
    GROUP BY student_id
),
total_sessions AS (
    SELECT COUNT(*) AS total FROM attendance_sessions
)
SELECT
    s.id,
    s.roll_number,
    s.name,
    s.email,
    COALESCE(p.sessions_present, 0)                             AS total_present,
    t.total - COALESCE(p.sessions_present, 0)                   AS total_absent,
    ROUND(
        CAST(COALESCE(p.sessions_present, 0) AS FLOAT)
        / CASE WHEN t.total = 0 THEN 1 ELSE t.total END * 100
    , 2)                                                        AS attendance_percentage
FROM       students s
LEFT JOIN  session_presence p ON p.student_id = s.id
CROSS JOIN total_sessions   t;
"""


# ─────────────────────────────────────────────────────────────────────────────
# Manager
# ─────────────────────────────────────────────────────────────────────────────

class DatabaseManager:
    """
    Manages all SQLite persistence for the Attendance System.

    Parameters
    ----------
    db_path : str
        Path to the SQLite database file.  Created automatically if absent.
    """

    EMBEDDING_DTYPE = np.float64
    EMBEDDING_DIM   = 128

    def __init__(self, db_path: str = "data/attendance.db") -> None:
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self._init_schema()

    # ── Connection ────────────────────────────────────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._conn() as conn:
            conn.execute(_CREATE_STUDENTS)
            conn.execute(_CREATE_EMBEDDINGS)
            conn.execute(_CREATE_SESSIONS)
            conn.execute(_CREATE_ATTENDANCE)
            conn.execute("DROP VIEW IF EXISTS student_attendance_summary")
            conn.execute(_CREATE_SUMMARY_VIEW)
            conn.commit()

    # ── Students ──────────────────────────────────────────────────────────────

    def add_student(
        self,
        name: str,
        roll_number: Optional[str] = None,
        email: Optional[str] = None,
        phone: Optional[str] = None,
    ) -> int:
        """
        Insert a new student and return their auto-generated database ID.

        If a student with the same name and roll_number already exists,
        returns the existing ID without inserting a duplicate.
        """
        with self._conn() as conn:
            # Avoid exact duplicates (same name + roll)
            existing = conn.execute(
                "SELECT id FROM students WHERE name = ? AND COALESCE(roll_number,'') = COALESCE(?,'') LIMIT 1",
                (name, roll_number),
            ).fetchone()
            if existing:
                return existing["id"]

            cursor = conn.execute(
                "INSERT INTO students (name, roll_number, email, phone) VALUES (?,?,?,?)",
                (name, roll_number, email, phone),
            )
            conn.commit()
            return cursor.lastrowid

    def get_all_students(self) -> List[Dict]:
        """Return a list of all students as dicts."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT id, roll_number, name, email FROM students ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_student(self, student_id: int) -> None:
        """Delete a student and all their embeddings / attendance records."""
        with self._conn() as conn:
            conn.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
            conn.execute("DELETE FROM embeddings  WHERE student_id = ?", (student_id,))
            conn.execute("DELETE FROM students    WHERE id = ?",         (student_id,))
            conn.commit()

    # ── Embeddings ────────────────────────────────────────────────────────────

    def add_embedding(self, student_id: int, embedding: np.ndarray) -> None:
        """
        Persist a 128-d face embedding for a student.

        The array is serialised to raw bytes (float64) before storage.
        """
        blob = embedding.astype(self.EMBEDDING_DTYPE).tobytes()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO embeddings (student_id, embedding) VALUES (?,?)",
                (student_id, blob),
            )
            conn.commit()

    def get_all_embeddings(self) -> List[Dict]:
        """
        Load every stored embedding along with its student's name.

        Returns
        -------
        list of dict
            Keys: ``student_id``, ``name``, ``roll_number``, ``embedding`` (np.ndarray).
        """
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT e.student_id, s.name, s.roll_number, e.embedding
                FROM   embeddings e
                JOIN   students   s ON s.id = e.student_id
                ORDER BY e.student_id
                """
            ).fetchall()

        result = []
        for row in rows:
            arr = np.frombuffer(row["embedding"], dtype=self.EMBEDDING_DTYPE).copy()
            if arr.shape == (self.EMBEDDING_DIM,):
                result.append({
                    "student_id":  row["student_id"],
                    "name":        row["name"],
                    "roll_number": row["roll_number"],
                    "embedding":   arr,
                })
        return result

    def embedding_count(self, student_id: int) -> int:
        """Return how many embeddings are stored for a student."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM embeddings WHERE student_id = ?", (student_id,)
            ).fetchone()
        return row["n"] if row else 0

    # ── Sessions ──────────────────────────────────────────────────────────────

    def open_session(self, label: Optional[str] = None) -> Tuple[bool, Optional[Dict], str]:
        """
        Open a new attendance session.

        Parameters
        ----------
        label : str, optional
            Human-readable name.  Auto-generated as ``Session YYYY-MM-DD HH:MM`` if omitted.

        Returns
        -------
        (success, session_dict, message)
        """
        # Only one active session allowed at a time
        if self.get_active_session() is not None:
            return False, None, "An active session is already open. Close it first."

        now   = datetime.now()
        label = label or f"Session {now.strftime('%Y-%m-%d %H:%M')}"
        date  = now.strftime("%Y-%m-%d")
        ts    = now.strftime("%Y-%m-%d %H:%M:%S")

        try:
            with self._conn() as conn:
                cursor = conn.execute(
                    "INSERT INTO attendance_sessions (label, session_date, started_at) VALUES (?,?,?)",
                    (label, date, ts),
                )
                conn.commit()
                session_id = cursor.lastrowid

            session = self._get_session_by_id(session_id)
            return True, session, f"Session '{label}' opened."
        except sqlite3.IntegrityError:
            return False, None, f"Session label '{label}' already exists. Use a unique name."

    def close_active_session(self) -> Tuple[bool, Optional[Dict], str]:
        """Close the currently active session."""
        session = self.get_active_session()
        if session is None:
            return False, None, "No active session to close."

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._conn() as conn:
            conn.execute(
                "UPDATE attendance_sessions SET is_active=0, ended_at=? WHERE id=?",
                (ts, session["id"]),
            )
            conn.commit()
        return True, session, f"Session '{session['label']}' closed."

    def get_active_session(self) -> Optional[Dict]:
        """Return the currently open session, or ``None``."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM attendance_sessions WHERE is_active=1 LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def get_all_sessions(self) -> List[Dict]:
        """Return all sessions ordered by most recent first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM attendance_sessions ORDER BY id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def _get_session_by_id(self, session_id: int) -> Optional[Dict]:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM attendance_sessions WHERE id=?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    # ── Attendance ────────────────────────────────────────────────────────────

    def mark_attendance(
        self, student_id: int, session_id: int
    ) -> Tuple[bool, str]:
        """
        Record a Present mark for *student_id* in *session_id*.

        The UNIQUE(student_id, session_id) constraint ensures a student is
        only recorded once per session even if detected multiple times.

        Returns
        -------
        (True, "Attendance marked") on first mark,
        (False, "Already marked")   on duplicate.
        """
        now  = datetime.now()
        date = now.strftime("%Y-%m-%d")
        time = now.strftime("%H:%M:%S")

        try:
            with self._conn() as conn:
                conn.execute(
                    """
                    INSERT INTO attendance (student_id, session_id, date, time, status)
                    VALUES (?,?,?,?,'Present')
                    """,
                    (student_id, session_id, date, time),
                )
                conn.commit()
            return True, "Attendance marked"
        except sqlite3.IntegrityError:
            return False, "Already marked"

    def get_session_attendance(self, session_id: int) -> List[Dict]:
        """
        Return all Present records for a session, sorted by time.
        """
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT a.id, s.roll_number, s.name, a.time, a.status
                FROM   attendance a
                JOIN   students   s ON s.id = a.student_id
                WHERE  a.session_id = ?
                ORDER BY a.time
                """,
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_daily_attendance(self) -> Dict:
        """
        Return today's attendance grouped by session.
        """
        today = datetime.now().strftime("%Y-%m-%d")
        with self._conn() as conn:
            sessions = conn.execute(
                "SELECT * FROM attendance_sessions WHERE session_date=? ORDER BY id",
                (today,),
            ).fetchall()
            result = []
            for sess in sessions:
                records = self.get_session_attendance(sess["id"])
                result.append({"session": dict(sess), "records": records})
        return {"date": today, "sessions": result}

    # ── Summary ───────────────────────────────────────────────────────────────

    def get_all_student_summaries(self) -> List[Dict]:
        """
        Return cumulative attendance stats for every student via the summary view.
        """
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM student_attendance_summary ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    # ── Export ────────────────────────────────────────────────────────────────

    def export_session_csv(self, session_id: int, path: str) -> int:
        """
        Export a single session's attendance to CSV.

        Returns
        -------
        int
            Number of records written.
        """
        import csv
        records = self.get_session_attendance(session_id)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["roll_number", "name", "time", "status"],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(records)
        return len(records)

    def export_summary_csv(self, path: str) -> int:
        """Export the full attendance summary to CSV."""
        import csv
        rows = self.get_all_student_summaries()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["roll_number", "name", "total_present",
                            "total_absent", "attendance_percentage"],
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)
