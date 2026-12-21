"""Черга завдань у SQLite: переживає перезапуск контейнера.

Статуси: pending → running → done | failed (після max_attempts) | skipped.
`running`, що лишився після падіння процесу, повертається в `pending` на старті.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["Job", "JobStore"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    item_id     TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    status      TEXT NOT NULL,
    attempts    INTEGER NOT NULL DEFAULT 0,
    last_error  TEXT,
    note        TEXT,
    cost_usd    REAL NOT NULL DEFAULT 0,
    output_path TEXT,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    finished_at REAL
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS spend (at REAL NOT NULL, item_id TEXT, usd REAL NOT NULL);
"""


@dataclass(frozen=True)
class Job:
    item_id: str
    name: str
    status: str
    attempts: int
    last_error: str | None
    note: str | None
    cost_usd: float
    output_path: str | None
    created_at: float
    updated_at: float
    finished_at: float | None

    def as_dict(self) -> dict:
        return dict(self.__dict__)


class JobStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._wake = threading.Event()
        with self._lock:
            self._db.executescript(_SCHEMA)
            self._db.execute(
                "UPDATE jobs SET status='pending', updated_at=? WHERE status='running'",
                (time.time(),),
            )

    # ---------- запис ----------

    def enqueue(self, item_id: str, name: str) -> bool:
        """Додає завдання. False — уже є (будь-який статус, крім skipped)."""
        now = time.time()
        with self._lock:
            row = self._db.execute(
                "SELECT status FROM jobs WHERE item_id=?", (item_id,)
            ).fetchone()
            if row is not None and row["status"] != "skipped":
                return False
            self._db.execute(
                "INSERT OR REPLACE INTO jobs(item_id, name, status, attempts, created_at, updated_at)"
                " VALUES (?, ?, 'pending', 0, ?, ?)",
                (item_id, name, now, now),
            )
        self._wake.set()
        return True

    def claim_next(self, item_id: str | None = None) -> Job | None:
        """Бере найстаріше pending (або конкретне, якщо воно pending)."""
        with self._lock:
            if item_id is None:
                row = self._db.execute(
                    "SELECT * FROM jobs WHERE status='pending' ORDER BY created_at LIMIT 1"
                ).fetchone()
            else:
                row = self._db.execute(
                    "SELECT * FROM jobs WHERE status='pending' AND item_id=?", (item_id,)
                ).fetchone()
            if row is None:
                return None
            self._db.execute(
                "UPDATE jobs SET status='running', attempts=attempts+1, updated_at=? WHERE item_id=?",
                (time.time(), row["item_id"]),
            )
            return self._get(row["item_id"])

    def finish(self, item_id: str, *, cost_usd: float, output_path: str, note: str = "") -> None:
        now = time.time()
        self._spend(item_id, cost_usd)
        self._update(
            item_id,
            "status='done', cost_usd=cost_usd+?, output_path=?, note=?, last_error=NULL, finished_at=?",
            (cost_usd, output_path, note, now),
        )

    def skip(self, item_id: str, reason: str) -> None:
        self._update(item_id, "status='skipped', note=?, finished_at=?", (reason, time.time()))

    def fail(self, item_id: str, error: str, *, cost_usd: float, max_attempts: int) -> str:
        """Повертає новий статус: pending (буде повтор) або failed."""
        self._spend(item_id, cost_usd)
        with self._lock:
            row = self._db.execute("SELECT attempts FROM jobs WHERE item_id=?", (item_id,)).fetchone()
        status = "failed" if row is None or row["attempts"] >= max_attempts else "pending"
        self._update(
            item_id,
            "status=?, last_error=?, cost_usd=cost_usd+?, finished_at=?",
            (status, error[:2000], cost_usd, time.time() if status == "failed" else None),
        )
        return status

    def retry(self, item_id: str) -> bool:
        with self._lock:
            changed = self._db.execute(
                "UPDATE jobs SET status='pending', attempts=0, updated_at=? "
                "WHERE item_id=? AND status IN ('failed','skipped','done')",
                (time.time(), item_id),
            ).rowcount
        if changed:
            self._wake.set()
        return bool(changed)

    def _spend(self, item_id: str, usd: float) -> None:
        if usd:
            with self._lock:
                self._db.execute(
                    "INSERT INTO spend(at, item_id, usd) VALUES (?, ?, ?)",
                    (time.time(), item_id, usd),
                )

    def _update(self, item_id: str, assignments: str, params: tuple) -> None:
        with self._lock:
            self._db.execute(
                f"UPDATE jobs SET {assignments}, updated_at=? WHERE item_id=?",
                (*params, time.time(), item_id),
            )

    # ---------- читання ----------

    def _get(self, item_id: str) -> Job | None:
        row = self._db.execute("SELECT * FROM jobs WHERE item_id=?", (item_id,)).fetchone()
        return Job(**dict(row)) if row else None

    def get(self, item_id: str) -> Job | None:
        with self._lock:
            return self._get(item_id)

    def list(self, status: str | None = None, limit: int = 200) -> list[Job]:
        query = "SELECT * FROM jobs"
        params: tuple = ()
        if status:
            query += " WHERE status=?"
            params = (status,)
        query += " ORDER BY updated_at DESC LIMIT ?"
        with self._lock:
            rows = self._db.execute(query, (*params, limit)).fetchall()
        return [Job(**dict(row)) for row in rows]

    def counts(self) -> dict[str, int]:
        with self._lock:
            rows = self._db.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
        return {row["status"]: row["n"] for row in rows}

    def spent_since(self, since: float) -> float:
        with self._lock:
            row = self._db.execute(
                "SELECT COALESCE(SUM(usd), 0) AS s FROM spend WHERE at >= ?", (since,)
            ).fetchone()
        return float(row["s"])

    def wait_for_work(self, timeout_s: float) -> None:
        self._wake.wait(timeout_s)
        self._wake.clear()


def start_of_today_utc(now: float | None = None) -> float:
    moment = datetime.fromtimestamp(now if now is not None else time.time(), tz=timezone.utc)
    return moment.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
