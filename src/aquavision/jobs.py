"""Video jobs: a SQLite table and one background worker."""

import json
import logging
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

logger = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    progress REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    finished_at REAL,
    error TEXT,
    result TEXT
);
CREATE TABLE IF NOT EXISTS tracks (
    job_id TEXT NOT NULL REFERENCES jobs (id) ON DELETE CASCADE,
    track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL,
    first_second REAL NOT NULL,
    last_second REAL NOT NULL,
    PRIMARY KEY (job_id, track_id)
);
CREATE INDEX IF NOT EXISTS tracks_by_class ON tracks (class_name);
"""


class InvalidVideo(ValueError):
    """The uploaded file cannot be processed; the message is safe to show to the client."""


class JobStore:
    """Persists jobs so that results survive a restart of the service."""

    def __init__(self, path: Path) -> None:
        """Create the tables and close jobs that a previous process left unfinished."""
        path.parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)
            db.execute(
                "UPDATE jobs SET status = 'failed', error = 'the service was restarted', "
                "finished_at = ? WHERE status IN ('queued', 'running')",
                (time.time(),),
            )

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self._path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def _execute(self, sql: str, values: tuple) -> None:
        with closing(self._connect()) as db, db:
            db.execute(sql, values)

    def create(self) -> str:
        """Add a queued job and return its id."""
        job_id = uuid.uuid4().hex
        self._execute(
            "INSERT INTO jobs (id, status, created_at) VALUES (?, 'queued', ?)",
            (job_id, time.time()),
        )
        return job_id

    def progress(self, job_id: str, share: float) -> None:
        """Mark a job as running and store how much is done."""
        self._execute(
            "UPDATE jobs SET status = 'running', progress = ? WHERE id = ?", (share, job_id)
        )

    def fail(self, job_id: str, message: str) -> None:
        """Close a job with an error message."""
        self._execute(
            "UPDATE jobs SET status = 'failed', error = ?, finished_at = ? WHERE id = ?",
            (message, time.time(), job_id),
        )

    def finish(self, job_id: str, result: dict) -> None:
        """Store the result and its tracks in one transaction."""
        with closing(self._connect()) as db, db:
            db.executemany(
                "INSERT INTO tracks VALUES (?, ?, ?, ?, ?)",
                [
                    (job_id, t["track_id"], t["class_name"], t["first_second"], t["last_second"])
                    for t in result["tracks"]
                ],
            )
            db.execute(
                "UPDATE jobs SET status = 'done', progress = 1, finished_at = ?, result = ? "
                "WHERE id = ?",
                (time.time(), json.dumps(result), job_id),
            )

    def get(self, job_id: str) -> dict | None:
        """Read one job, or None if it does not exist."""
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        return dict(row) | {"result": json.loads(row["result"]) if row["result"] else None}

    def statistics(self) -> dict:
        """Totals over all finished jobs."""
        with closing(self._connect()) as db:
            jobs = db.execute("SELECT status, COUNT(*) AS n FROM jobs GROUP BY status").fetchall()
            classes = db.execute(
                "SELECT class_name, COUNT(*) AS animals, COUNT(DISTINCT job_id) AS videos, "
                "AVG(last_second - first_second) AS mean_seconds_visible "
                "FROM tracks GROUP BY class_name ORDER BY animals DESC"
            ).fetchall()
        return {"jobs": {r["status"]: r["n"] for r in jobs}, "classes": [dict(r) for r in classes]}


class QueueFull(RuntimeError):
    """Too many videos are waiting."""


class JobRunner:
    """Processes videos one after another, because each one already uses all CPU cores."""

    def __init__(self, store: JobStore, max_waiting: int = 8) -> None:
        """Start the worker thread."""
        self._store = store
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="video")
        self._slots = threading.BoundedSemaphore(max_waiting)

    def submit(self, video: Path, process: Callable[[Path, Callable[[float], None]], dict]) -> str:
        """Queue ``process(video, report_progress)``; the file is deleted afterwards."""
        if not self._slots.acquire(blocking=False):
            raise QueueFull("too many videos are waiting, try again later")
        job_id = self._store.create()
        self._pool.submit(self._run, job_id, video, process)
        return job_id

    def _run(self, job_id: str, video: Path, process: Callable) -> None:
        try:
            self._store.progress(job_id, 0.0)
            self._store.finish(
                job_id, process(video, lambda share: self._store.progress(job_id, share))
            )
        except InvalidVideo as error:
            self._store.fail(job_id, str(error))
        except Exception:
            logger.exception("job %s failed", job_id)
            self._store.fail(job_id, "internal error while processing the video")
        finally:
            video.unlink(missing_ok=True)
            self._slots.release()

    def close(self) -> None:
        """Wait for the running job and drop the waiting ones."""
        self._pool.shutdown(wait=True, cancel_futures=True)
