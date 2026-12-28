"""SQLite store and queue.

The api and the worker each open the same file. `Store` is plain synchronous
code.
`Database` runs it on one thread, so that it never blocks the event loop.
"""

import asyncio
import fcntl
import json
import math
import sqlite3
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Concatenate, Self

from ocr_pipeline.schemas import (
    EventType,
    FinalStatus,
    JobState,
    PageState,
    Stage,
)

BUSY_TIMEOUT_S = 5.0

# job_no is the age of a job and the short key inside the database. Callers
# dont see it.
# The JSON results are the last columns of `pages`, so reading a state does not
# read them.
SCHEMA = """
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS jobs (
    job_no           INTEGER PRIMARY KEY,
    job_id           TEXT NOT NULL UNIQUE,
    trace_id         TEXT NOT NULL,
    files            TEXT NOT NULL,             -- JSON list of {name, path}
    created_at       REAL NOT NULL,
    state            TEXT NOT NULL DEFAULT 'processing',
    error            TEXT,
    total_pages      INTEGER,                   -- NULL until the pages are counted
    last_seq         INTEGER NOT NULL DEFAULT 0,
    in_order_through INTEGER NOT NULL DEFAULT 0,
    highest_finished INTEGER NOT NULL DEFAULT 0,
    done             INTEGER NOT NULL DEFAULT 0,
    degraded         INTEGER NOT NULL DEFAULT 0,
    failed           INTEGER NOT NULL DEFAULT 0
);
-- Holds unfinished jobs only, so it stays small. Uncounted jobs (NULL) come first.
CREATE INDEX IF NOT EXISTS unfinished_jobs ON jobs (total_pages) WHERE state = 'processing';

CREATE TABLE IF NOT EXISTS pages (
    job_no          INTEGER NOT NULL,
    page_num        INTEGER NOT NULL,
    file_index      INTEGER NOT NULL,
    file_page       INTEGER NOT NULL,
    state           TEXT NOT NULL DEFAULT 'waiting_layout',
    attempts        INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL,
    error           TEXT,
    layout          BLOB,
    result          BLOB,
    PRIMARY KEY (job_no, page_num)
);
CREATE INDEX IF NOT EXISTS page_queue ON pages (state, page_num, job_no);

CREATE TABLE IF NOT EXISTS events (
    job_no           INTEGER NOT NULL,
    seq              INTEGER NOT NULL,
    type             TEXT NOT NULL,
    page_num         INTEGER,
    in_order_through INTEGER NOT NULL,
    highest_finished INTEGER NOT NULL,
    PRIMARY KEY (job_no, seq)
) WITHOUT ROWID;

COMMIT;
"""

WAITING_STATE = {
    Stage.LAYOUT: PageState.WAITING_LAYOUT,
    Stage.VLM: PageState.WAITING_VLM,
}

READY_PAGES = """
    SELECT job_id, page_num, trace_id, attempts, files -> file_index, file_page
    FROM pages JOIN jobs USING (job_no)
    WHERE pages.state = ? AND next_attempt_at <= ?
    ORDER BY page_num, job_no
    LIMIT ?
"""

# Ends every page update: it matches nothing if the page has already left the
# stage.
PAGE_STILL_IN_STAGE = """
    WHERE job_no = (SELECT job_no FROM jobs WHERE job_id = ?) AND page_num = ? AND state = ?
"""

# For queries on a list of job IDs, passed as one JSON parameter.
JOB_ID_IN_LIST = "job_id IN (SELECT value FROM json_each(?))"


@dataclass(frozen=True, slots=True)
class StoredFile:
    name: str  # original file name
    path: str  # where it is on the shared volume


@dataclass(frozen=True, slots=True)
class PageSource:
    file_index: int  # position in the job's list of files, from 0
    file_page: int  # page inside that file, from 1


@dataclass(frozen=True, slots=True)
class NewJob:
    job_id: str
    trace_id: str
    files: list[StoredFile]


@dataclass(frozen=True, slots=True)
class ReadyPage:
    job_id: str
    page_num: int
    trace_id: str
    attempts: int  # failed attempts so far in this stage
    file: StoredFile
    file_page: int


@dataclass(frozen=True, slots=True)
class JobProgress:
    job_id: str
    state: JobState
    total_pages: int | None  # None: not counted yet
    last_seq: int
    in_order_through: int  # pages 1 to this one are all final
    highest_finished: int


@dataclass(frozen=True, slots=True)
class JobStatus(JobProgress):
    done: int
    degraded: int
    failed: int
    error: str | None
    created_at: float


@dataclass(frozen=True, slots=True)
class Event:
    seq: int
    type: EventType
    page_num: int | None
    in_order_through: int
    highest_finished: int
    status: str | None  # of the page
    error: str | None  # of the page, or of the job for job_failed
    result: bytes | None  # page result as JSON


@dataclass(frozen=True, slots=True)
class QueueStats:
    depth: int  # all pages in the stage, also those waiting to retry
    lag_s: float  # how long the longest-waiting ready page has been ready


@dataclass(frozen=True, slots=True)
class Finished:
    applied: bool  # False: late or duplicate result, nothing was changed
    job_ended: bool


class Store:
    """All SQL of the service. Use one instance on one thread only."""

    def __init__(self, path: Path) -> None:
        # isolation_level=None: Python starts no transactions by itself, we do.
        self._db = sqlite3.connect(
            path, timeout=BUSY_TIMEOUT_S, isolation_level=None
        )
        self._db.execute("PRAGMA synchronous = NORMAL")
        self._db.execute("PRAGMA cache_size = -2000")  # negative means KiB
        # Switching a new file to WAL ignores the busy timeout, so when the api
        # and the worker start together one of them would fail. This lock lets
        # one of them set up the file first.
        with open(f"{path}.setup-lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self._db.execute("PRAGMA journal_mode = WAL")
            self._db.executescript(SCHEMA)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        """Take the write lock first, so that what we read cannot change before
        we write."""
        with self._db:  # commits, or rolls back on any exception
            self._db.execute("BEGIN IMMEDIATE")
            yield

    # --- Used by the api ---

    def create_job(self, job: NewJob, now: float) -> None:
        files = json.dumps([asdict(file) for file in job.files])
        with self._transaction():
            self._db.execute(
                "INSERT INTO jobs (job_id, trace_id, files, created_at) VALUES (?, ?, ?, ?)",
                (job.job_id, job.trace_id, files, now),
            )

    def unfinished_jobs(self) -> int:
        row = self._db.execute(
            "SELECT count(*) FROM jobs WHERE state = 'processing'"
        ).fetchone()
        return int(row[0])

    def job_status(self, job_id: str) -> JobStatus | None:
        row = self._db.execute(
            """
            SELECT state, job_id, total_pages, last_seq, in_order_through, highest_finished,
                   done, degraded, failed, error, created_at
            FROM jobs WHERE job_id = ?
            """,
            (job_id,),
        ).fetchone()
        if row is None:
            return None
        state, job_id, *rest = row
        return JobStatus(job_id, JobState(state), *rest)

    def progress(self, job_ids: Collection[str]) -> dict[str, JobProgress]:
        """Unknown jobs are left out."""
        rows = self._db.execute(
            f"""
            SELECT job_id, state, total_pages, last_seq, in_order_through, highest_finished
            FROM jobs WHERE {JOB_ID_IN_LIST}
            """,
            (json.dumps(list(job_ids)),),
        ).fetchall()
        return {
            job_id: JobProgress(job_id, JobState(state), *rest)
            for job_id, state, *rest in rows
        }

    def events_after(self, job_id: str, seq: int, limit: int) -> list[Event]:
        rows = self._db.execute(
            """
            SELECT seq, type, events.page_num, events.in_order_through, events.highest_finished,
                   pages.state, coalesce(pages.error, jobs.error), result
            FROM jobs
            JOIN events USING (job_no)
            LEFT JOIN pages ON pages.job_no = events.job_no AND pages.page_num = events.page_num
            WHERE job_id = ? AND seq > ?
            ORDER BY seq
            LIMIT ?
            """,
            (job_id, seq, limit),
        ).fetchall()
        return [
            Event(seq, EventType(type_), *rest) for seq, type_, *rest in rows
        ]

    # --- Used by the worker ---

    def uncounted_jobs(self, limit: int) -> list[NewJob]:
        """Jobs whose pages are not counted yet, oldest first."""
        rows = self._db.execute(
            """
            SELECT job_id, trace_id, files FROM jobs
            WHERE state = 'processing' AND total_pages IS NULL
            ORDER BY job_no LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [
            NewJob(
                job_id,
                trace_id,
                [StoredFile(**file) for file in json.loads(files)],
            )
            for job_id, trace_id, files in rows
        ]

    def save_page_count(
        self, job_id: str, pages: list[PageSource], now: float
    ) -> bool:
        """Create the pages, numbered from 1 in list order. False if they were
        already counted."""
        if not pages:
            raise ValueError(
                "a job without pages can never complete, use fail_job"
            )
        with self._transaction():
            row = self._db.execute(
                """
                SELECT job_no FROM jobs
                WHERE job_id = ? AND state = 'processing' AND total_pages IS NULL
                """,
                (job_id,),
            ).fetchone()
            if row is None:
                return False
            job_no = row[0]
            self._db.execute(
                "UPDATE jobs SET total_pages = ? WHERE job_no = ?",
                (len(pages), job_no),
            )
            self._db.executemany(
                """
                INSERT INTO pages (job_no, page_num, file_index, file_page, next_attempt_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (job_no, page_num, page.file_index, page.file_page, now)
                    for page_num, page in enumerate(pages, start=1)
                ],
            )
            return True

    def fail_job(self, job_id: str, reason: str) -> bool:
        """End a job whose file cannot be processed. Only possible before its
        pages are counted."""
        with self._transaction():
            updated = self._db.execute(
                """
                UPDATE jobs SET state = 'failed', error = ?, last_seq = 1
                WHERE job_id = ? AND state = 'processing' AND total_pages IS NULL
                """,
                (reason, job_id),
            )
            if updated.rowcount == 0:
                return False
            self._db.execute(
                """
                INSERT INTO events (job_no, seq, type, in_order_through, highest_finished)
                SELECT job_no, last_seq, ?, 0, 0 FROM jobs WHERE job_id = ?
                """,
                (EventType.JOB_FAILED, job_id),
            )
            return True

    def ready_pages(
        self, stage: Stage, now: float, limit: int
    ) -> list[ReadyPage]:
        """The next pages of a stage: page number first, then the oldest job.

        The store does not know which pages are being worked on, so they are
        returned too.
        """
        rows = self._db.execute(
            READY_PAGES, (WAITING_STATE[stage], now, limit)
        ).fetchall()
        return [
            ReadyPage(
                job_id,
                page_num,
                trace_id,
                attempts,
                StoredFile(**json.loads(file)),
                file_page,
            )
            for job_id, page_num, trace_id, attempts, file, file_page in rows
        ]

    def waiting_vlm_pages(self, limit: int) -> list[ReadyPage]:
        """Like `ready_pages`, but also pages whose retry is not due yet."""
        return self.ready_pages(Stage.VLM, math.inf, limit)

    def layout_result(self, job_id: str, page_num: int) -> bytes:
        row = self._db.execute(
            "SELECT layout FROM pages JOIN jobs USING (job_no) WHERE job_id = ? AND page_num = ?",
            (job_id, page_num),
        ).fetchone()
        if row is None or row[0] is None:
            raise LookupError(
                f"no layout result for job {job_id}, page {page_num}"
            )
        return bytes(row[0])

    def save_layout(
        self, job_id: str, page_num: int, layout: bytes, now: float
    ) -> bool:
        """Save the layout result and move the page to the VLM queue with fresh
        attempts."""
        with self._transaction():
            updated = self._db.execute(
                f"""
                UPDATE pages
                SET state = ?, layout = ?, attempts = 0, next_attempt_at = ?, error = NULL
                {PAGE_STILL_IN_STAGE}
                """,
                (
                    PageState.WAITING_VLM,
                    layout,
                    now,
                    job_id,
                    page_num,
                    PageState.WAITING_LAYOUT,
                ),
            )
            return updated.rowcount == 1

    def retry_page(
        self,
        job_id: str,
        page_num: int,
        stage: Stage,
        not_before: float,
        error: str,
    ) -> bool:
        """Record a failed attempt. The page stays in its queue and is not ready
        until then."""
        with self._transaction():
            updated = self._db.execute(
                f"""
                UPDATE pages SET attempts = attempts + 1, next_attempt_at = ?, error = ?
                {PAGE_STILL_IN_STAGE}
                """,
                (not_before, error, job_id, page_num, WAITING_STATE[stage]),
            )
            return updated.rowcount == 1

    def finish_page(
        self,
        job_id: str,
        page_num: int,
        stage: Stage,
        status: FinalStatus,
        result: bytes,
        error: str | None,
    ) -> Finished:
        """Save the final result, its event and the job's counters together.

        The last page also completes the job.
        """
        with self._transaction():
            updated = self._db.execute(
                f"UPDATE pages SET state = ?, result = ?, error = ? {PAGE_STILL_IN_STAGE}",
                (status, result, error, job_id, page_num, WAITING_STATE[stage]),
            )
            if updated.rowcount == 0:
                return Finished(applied=False, job_ended=False)

            (
                job_no,
                total_pages,
                last_seq,
                in_order_through,
                highest_finished,
            ) = self._db.execute(
                """
                SELECT job_no, total_pages, last_seq, in_order_through, highest_finished
                FROM jobs WHERE job_id = ?
                """,
                (job_id,),
            ).fetchone()
            first_unfinished = self._db.execute(
                """
                SELECT page_num FROM pages
                WHERE job_no = ? AND page_num > ? AND state IN ('waiting_layout', 'waiting_vlm')
                ORDER BY page_num LIMIT 1
                """,
                (job_no, in_order_through),
            ).fetchone()
            in_order_through = (
                first_unfinished[0] - 1 if first_unfinished else total_pages
            )
            highest_finished = max(highest_finished, page_num)
            job_ended = first_unfinished is None

            events: list[tuple[EventType, int | None]] = [
                (EventType.PAGE_COMPLETED, page_num)
            ]
            if job_ended:
                events.append((EventType.JOB_COMPLETED, None))
            self._db.executemany(
                """
                INSERT INTO events
                    (job_no, seq, type, page_num, in_order_through, highest_finished)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        job_no,
                        seq,
                        event_type,
                        event_page,
                        in_order_through,
                        highest_finished,
                    )
                    for seq, (event_type, event_page) in enumerate(
                        events, start=last_seq + 1
                    )
                ],
            )
            self._db.execute(
                """
                UPDATE jobs
                SET state = ?, last_seq = ?, in_order_through = ?, highest_finished = ?,
                    done = done + (? = 'done'),
                    degraded = degraded + (? = 'degraded'),
                    failed = failed + (? = 'failed')
                WHERE job_no = ?
                """,
                (
                    JobState.COMPLETED if job_ended else JobState.PROCESSING,
                    last_seq + len(events),
                    in_order_through,
                    highest_finished,
                    status,
                    status,
                    status,
                    job_no,
                ),
            )
            return Finished(applied=True, job_ended=job_ended)

    def queue_stats(self, stage: Stage, now: float) -> QueueStats:
        depth, ready_since = self._db.execute(
            """
            SELECT count(*), min(next_attempt_at) FILTER (WHERE next_attempt_at <= ?)
            FROM pages WHERE state = ?
            """,
            (now, WAITING_STATE[stage]),
        ).fetchone()
        return QueueStats(
            depth, lag_s=0.0 if ready_since is None else now - ready_since
        )

    def ended_jobs(self, job_ids: Collection[str]) -> set[str]:
        """Those of the given jobs that are completed or failed."""
        rows = self._db.execute(
            f"SELECT job_id FROM jobs WHERE {JOB_ID_IN_LIST} AND state != 'processing'",
            (json.dumps(list(job_ids)),),
        ).fetchall()
        return {job_id for (job_id,) in rows}

    def known_jobs(self, job_ids: Collection[str]) -> set[str]:
        """Those of the given jobs that exist."""
        rows = self._db.execute(
            f"SELECT job_id FROM jobs WHERE {JOB_ID_IN_LIST}",
            (json.dumps(list(job_ids)),),
        ).fetchall()
        return {job_id for (job_id,) in rows}


class Database:
    """Runs Store methods on one dedicated thread, in the order they are
    called."""

    def __init__(self, store: Store, thread: ThreadPoolExecutor) -> None:
        """Use `Database.open`: the store must have been created on that
        thread."""
        self._store = store
        self._thread = thread

    @classmethod
    async def open(cls, path: Path) -> Self:
        thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="store")
        try:
            store = await asyncio.get_running_loop().run_in_executor(
                thread, Store, path
            )
        except BaseException:
            thread.shutdown(wait=False)
            raise
        return cls(store, thread)

    async def run[**P, T](
        self,
        method: Callable[Concatenate[Store, P], T],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        """Example: `await db.run(Store.create_job, job, now)`.

        If the caller is cancelled, a method that is already running still
        finishes and commits.
        One that has not started yet never runs.
        """
        call = partial(method, self._store, *args, **kwargs)
        return await asyncio.get_running_loop().run_in_executor(
            self._thread, call
        )

    async def close(self) -> None:
        """Calls made before this one still finish first."""
        try:
            await self.run(Store.close)
        finally:
            self._thread.shutdown(wait=False)
