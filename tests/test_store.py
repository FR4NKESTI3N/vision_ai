"""Store and Database, including crashes and two processes on one file."""

import asyncio
import multiprocessing
import sqlite3
import threading
import time
from collections.abc import Iterator
from multiprocessing.connection import Connection
from multiprocessing.synchronize import Barrier
from pathlib import Path

import pytest

from ocr_pipeline.schemas import EventType, JobState, Stage
from ocr_pipeline.store import (
    READY_PAGES,
    Database,
    Finished,
    JobProgress,
    NewJob,
    PageSource,
    Store,
    StoredFile,
)

NOT_APPLIED = Finished(applied=False, job_ended=False)

# Child processes start fresh, as the real services do.
spawn = multiprocessing.get_context("spawn")


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    return tmp_path / "pipeline.db"


@pytest.fixture
def store(db_path: Path) -> Iterator[Store]:
    store = Store(db_path)
    yield store
    store.close()


def new_job(job_id: str) -> NewJob:
    return NewJob(
        job_id,
        f"trace-{job_id}",
        [StoredFile("report.pdf", f"/data/{job_id}.pdf")],
    )


def add_job(store: Store, job_id: str, pages: int, now: float = 100.0) -> None:
    store.create_job(new_job(job_id), now)
    assert store.save_page_count(
        job_id, [PageSource(0, n + 1) for n in range(pages)], now
    )


def add_job_at_vlm(store: Store, job_id: str, pages: int) -> None:
    add_job(store, job_id, pages)
    for page_num in range(1, pages + 1):
        assert store.save_layout(job_id, page_num, b"layout", 100.0)


def finish(store: Store, job_id: str, page_num: int) -> Finished:
    return store.finish_page(
        job_id, page_num, Stage.VLM, "done", result_of(page_num), None
    )


def result_of(page_num: int) -> bytes:
    return b'{"page_num": %d}' % page_num


def queue(
    store: Store, stage: Stage, now: float = 1000.0
) -> list[tuple[str, int]]:
    return [
        (page.job_id, page.page_num)
        for page in store.ready_pages(stage, now, 1000)
    ]


def check_nothing_half_saved(store: Store, job_id: str) -> set[int]:
    """Work out the job's counters again from its events. Returns the finished
    pages."""
    status = store.job_status(job_id)
    assert status is not None and status.total_pages is not None
    events = store.events_after(job_id, 0, 10_000)
    assert [event.seq for event in events] == list(
        range(1, status.last_seq + 1)
    )

    finished: set[int] = set()
    for event in events:
        if event.type == EventType.PAGE_COMPLETED:
            assert event.page_num is not None and event.page_num not in finished
            assert event.status == "done"
            assert event.result == result_of(event.page_num)
            finished.add(event.page_num)
        first_missing = min(set(range(1, status.total_pages + 2)) - finished)
        assert event.in_order_through == first_missing - 1
        assert event.highest_finished == max(finished)

    waiting = {
        page_num for job, page_num in queue(store, Stage.VLM) if job == job_id
    }
    assert waiting == set(range(1, status.total_pages + 1)) - finished
    assert status.done == len(finished)
    ended = [event for event in events if event.type == EventType.JOB_COMPLETED]
    assert len(ended) == (0 if waiting else 1)
    assert status.state == (
        JobState.PROCESSING if waiting else JobState.COMPLETED
    )
    return finished


# --- Life of a job ---


def test_full_life_with_pages_finishing_out_of_order(store: Store) -> None:
    store.create_job(new_job("a"), 100.0)
    assert store.uncounted_jobs(10) == [new_job("a")]
    assert store.progress(["a", "unknown"]) == {
        "a": JobProgress("a", JobState.PROCESSING, None, 0, 0, 0)
    }

    assert store.save_page_count(
        "a", [PageSource(0, n) for n in (1, 2, 3, 4)], 101.0
    )
    assert store.uncounted_jobs(10) == []
    assert not store.save_page_count("a", [PageSource(0, 1)], 102.0), (
        "counted only once"
    )

    for page_num in (1, 2, 3, 4):
        assert store.save_layout("a", page_num, b"layout %d" % page_num, 103.0)
    assert store.layout_result("a", 3) == b"layout 3"

    assert [
        finish(store, "a", page_num).job_ended for page_num in (3, 1, 4, 2)
    ] == [
        False,
        False,
        False,
        True,
    ]

    events = store.events_after("a", 0, 100)
    page, completed = EventType.PAGE_COMPLETED, EventType.JOB_COMPLETED
    assert [
        (e.seq, e.type, e.page_num, e.in_order_through, e.highest_finished)
        for e in events
    ] == [
        (1, page, 3, 0, 3),
        (2, page, 1, 1, 3),
        (3, page, 4, 1, 4),
        (4, page, 2, 4, 4),
        (5, completed, None, 4, 4),
    ]
    assert [e.result for e in events] == [*map(result_of, (3, 1, 4, 2)), None]
    assert [e.status for e in events] == ["done"] * 4 + [None]

    assert store.events_after("a", 1, 2) == events[1:3], (
        "continues after a seq, up to the limit"
    )
    assert store.events_after("a", 5, 100) == []

    status = store.job_status("a")
    assert status is not None
    assert (status.state, status.total_pages, status.last_seq) == (
        JobState.COMPLETED,
        4,
        5,
    )
    assert (status.done, status.degraded, status.failed) == (4, 0, 0)
    assert (status.error, status.created_at) == (None, 100.0)


def test_job_with_failed_and_degraded_pages_still_completes(
    store: Store,
) -> None:
    add_job(store, "a", 3)
    store.save_layout("a", 1, b"layout", 100.0)
    store.save_layout("a", 2, b"layout", 100.0)
    finish(store, "a", 1)
    store.finish_page("a", 2, Stage.VLM, "degraded", b"{}", "timeout")
    last = store.finish_page(
        "a", 3, Stage.LAYOUT, "failed", b"{}", "status 500"
    )
    assert last == Finished(applied=True, job_ended=True)

    status = store.job_status("a")
    assert status is not None and status.state == JobState.COMPLETED
    assert (status.done, status.degraded, status.failed) == (1, 1, 1)
    assert [(e.status, e.error) for e in store.events_after("a", 0, 10)] == [
        ("done", None),
        ("degraded", "timeout"),
        ("failed", "status 500"),
        (None, None),
    ]


def test_failed_job(store: Store) -> None:
    store.create_job(new_job("a"), 100.0)
    assert store.fail_job("a", "file is encrypted")
    assert not store.fail_job("a", "again")
    assert not store.save_page_count("a", [PageSource(0, 1)], 101.0)

    status = store.job_status("a")
    assert status is not None
    assert (status.state, status.error) == (
        JobState.FAILED,
        "file is encrypted",
    )
    assert (status.total_pages, status.last_seq) == (None, 1)
    [event] = store.events_after("a", 0, 10)
    assert (event.seq, event.type, event.error) == (
        1,
        EventType.JOB_FAILED,
        "file is encrypted",
    )
    assert store.uncounted_jobs(10) == []


def test_job_with_counted_pages_cannot_fail_as_a_whole(store: Store) -> None:
    add_job(store, "a", 1)
    assert not store.fail_job("a", "too late")
    assert store.events_after("a", 0, 10) == []


def test_job_without_pages_is_refused(store: Store) -> None:
    store.create_job(new_job("a"), 100.0)
    with pytest.raises(ValueError, match="fail_job"):
        store.save_page_count("a", [], 101.0)


def test_questions_about_several_jobs(store: Store) -> None:
    store.create_job(new_job("waiting"), 100.0)
    add_job_at_vlm(store, "completed", 1)
    finish(store, "completed", 1)
    store.create_job(new_job("failed"), 100.0)
    store.fail_job("failed", "unreadable")

    ids = ["waiting", "completed", "failed", "unknown"]
    assert store.unfinished_jobs() == 1
    assert store.ended_jobs(ids) == {"completed", "failed"}
    assert store.known_jobs(ids) == {"waiting", "completed", "failed"}
    assert store.known_jobs([]) == set()
    assert store.job_status("unknown") is None
    assert store.events_after("unknown", 0, 10) == []


# --- Late results and retries ---


def test_late_and_duplicate_results_change_nothing(store: Store) -> None:
    add_job(store, "a", 2)
    assert finish(store, "a", 1) == NOT_APPLIED, "still at layout"
    assert store.save_layout("a", 1, b"first", 100.0)
    assert not store.save_layout("a", 1, b"second", 100.0)
    assert not store.retry_page("a", 1, Stage.LAYOUT, 500.0, "late")
    assert store.layout_result("a", 1) == b"first"

    assert finish(store, "a", 1).applied
    before = (store.job_status("a"), store.events_after("a", 0, 10))
    assert (
        store.finish_page("a", 1, Stage.VLM, "degraded", b"{}", "late")
        == NOT_APPLIED
    )
    assert not store.retry_page("a", 1, Stage.VLM, 500.0, "late")
    assert finish(store, "a", 99) == NOT_APPLIED
    assert finish(store, "unknown", 1) == NOT_APPLIED
    assert (store.job_status("a"), store.events_after("a", 0, 10)) == before


def test_retry_uses_an_attempt_and_delays_the_page(store: Store) -> None:
    add_job(store, "a", 1)
    assert store.retry_page("a", 1, Stage.LAYOUT, 200.0, "timeout")
    assert store.ready_pages(Stage.LAYOUT, 199.9, 10) == []
    [page] = store.ready_pages(Stage.LAYOUT, 200.0, 10)
    assert page.attempts == 1


def test_attempts_start_again_at_the_vlm(store: Store) -> None:
    add_job(store, "a", 1)
    store.retry_page("a", 1, Stage.LAYOUT, 100.0, "timeout")
    store.retry_page("a", 1, Stage.LAYOUT, 100.0, "timeout")
    store.save_layout("a", 1, b"layout", 150.0)
    [page] = store.ready_pages(Stage.VLM, 150.0, 10)
    assert page.attempts == 0

    store.retry_page("a", 1, Stage.VLM, 900.0, "timeout")
    assert store.ready_pages(Stage.VLM, 150.0, 10) == []
    [page] = store.waiting_vlm_pages(10)
    assert page.attempts == 1


def test_error_of_a_retry_is_gone_when_the_page_succeeds(store: Store) -> None:
    add_job_at_vlm(store, "a", 1)
    store.retry_page("a", 1, Stage.VLM, 100.0, "timeout")
    finish(store, "a", 1)
    assert store.events_after("a", 0, 1)[0].error is None


def test_layout_result_that_does_not_exist(store: Store) -> None:
    add_job(store, "a", 1)
    with pytest.raises(LookupError):
        store.layout_result("a", 1)


# --- Queue ---


def test_queue_order_is_page_number_then_oldest_job(store: Store) -> None:
    add_job(store, "z-oldest", 3)
    add_job(store, "m-middle", 1)
    add_job(store, "a-newest", 2)
    assert queue(store, Stage.LAYOUT) == [
        ("z-oldest", 1),
        ("m-middle", 1),
        ("a-newest", 1),
        ("z-oldest", 2),
        ("a-newest", 2),
        ("z-oldest", 3),
    ]
    assert len(store.ready_pages(Stage.LAYOUT, 1000.0, 2)) == 2


def test_ready_page_points_to_its_file(store: Store) -> None:
    files = [
        StoredFile("façade.png", "/data/0"),
        StoredFile("b.tiff", "/data/1"),
    ]
    store.create_job(NewJob("a", "trace", files), 100.0)
    store.save_page_count(
        "a", [PageSource(0, 1), PageSource(1, 1), PageSource(1, 2)], 100.0
    )
    pages = store.ready_pages(Stage.LAYOUT, 100.0, 10)
    assert [(p.page_num, p.file, p.file_page, p.trace_id) for p in pages] == [
        (1, files[0], 1, "trace"),
        (2, files[1], 1, "trace"),
        (3, files[1], 2, "trace"),
    ]


def test_queue_stats(store: Store) -> None:
    assert store.queue_stats(Stage.LAYOUT, 100.0).lag_s == 0
    add_job(store, "a", 3, now=100.0)
    store.retry_page("a", 1, Stage.LAYOUT, 500.0, "timeout")
    store.save_layout("a", 2, b"layout", 104.0)

    layout = store.queue_stats(Stage.LAYOUT, 110.0)
    assert (layout.depth, layout.lag_s) == (2, 10.0)
    vlm = store.queue_stats(Stage.VLM, 110.0)
    assert (vlm.depth, vlm.lag_s) == (1, 6.0)


def query_plan(
    store: Store, sql: str, parameters: tuple[object, ...] = ()
) -> str:
    rows = store._db.execute(f"EXPLAIN QUERY PLAN {sql}", parameters).fetchall()
    return "\n".join(row[3] for row in rows)


def test_queue_reads_the_index_and_does_not_sort(store: Store) -> None:
    plan = query_plan(store, READY_PAGES, ("waiting_vlm", 100.0, 10))
    assert "pages USING INDEX page_queue (state=?)" in plan
    assert "SCAN" not in plan
    assert "TEMP B-TREE" not in plan


def test_polling_does_not_slow_down_with_finished_jobs(store: Store) -> None:
    with store._transaction():
        store._db.executemany(
            """
            INSERT INTO jobs (job_id, trace_id, files, created_at, state, total_pages)
            VALUES (?, 't', '[]', 0, ?, 1)
            """,  # noqa: E501
            [
                (f"old-{n}", "completed" if n % 2 else "failed")
                for n in range(100_000)
            ],
        )
    store.create_job(new_job("new"), 100.0)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        assert store.unfinished_jobs() == 1
        assert store.uncounted_jobs(10) == [new_job("new")]
        times.append(time.perf_counter() - start)
    # Reading all 100,000 jobs takes several times longer.
    assert min(times) < 0.001


def test_queue_is_fast_with_50_000_waiting_pages(store: Store) -> None:
    for n in range(500):
        add_job(store, f"job-{n}", 100)
    times = []
    for _ in range(20):
        start = time.perf_counter()
        assert len(store.ready_pages(Stage.LAYOUT, 100.0, 10)) == 10
        times.append(time.perf_counter() - start)
    print(
        f"ready_pages with 50,000 waiting: {sorted(times)[10] * 1e6:.0f} "
        "microseconds"
    )
    assert min(times) < 0.001


# --- Crashes and two processes ---


def finish_until_killed(db_path: Path, pipe: Connection) -> None:
    store = Store(db_path)
    for page_num in range(1000, 0, -1):
        finish(store, "a", page_num)
        pipe.send(page_num)


@pytest.mark.parametrize("pages_before_kill", [1, 50, 333])
def test_kill_between_writes(
    db_path: Path, store: Store, pages_before_kill: int
) -> None:
    add_job_at_vlm(store, "a", 1000)
    receiver, sender = spawn.Pipe(duplex=False)
    child = spawn.Process(target=finish_until_killed, args=(db_path, sender))
    child.start()
    reported = {receiver.recv() for _ in range(pages_before_kill)}
    child.kill()
    child.join()
    assert child.exitcode == -9

    reopened = Store(db_path)
    finished = check_nothing_half_saved(reopened, "a")
    assert reported <= finished, "a write that returned is saved"
    assert len(finished) < 1000, "the kill came too late to test anything"
    reopened.close()


def stop_before(statement: str, db_path: Path, pipe: Connection) -> None:
    """Finish the last page of a job, but hang when SQLite is about to run
    `statement`."""

    def on_statement(sql: str) -> None:
        if sql.strip().startswith(statement):
            pipe.send("inside the transaction")
            time.sleep(60)

    store = Store(db_path)
    store._db.set_trace_callback(on_statement)
    finish(store, "a", 2)


@pytest.mark.parametrize(
    "statement", ["INSERT INTO events", "UPDATE jobs", "COMMIT"]
)
def test_kill_inside_a_write(
    db_path: Path, store: Store, statement: str
) -> None:
    add_job_at_vlm(store, "a", 2)
    finish(store, "a", 1)
    receiver, sender = spawn.Pipe(duplex=False)
    child = spawn.Process(target=stop_before, args=(statement, db_path, sender))
    child.start()
    assert receiver.poll(30)
    child.kill()
    child.join()

    reopened = Store(db_path)
    assert check_nothing_half_saved(reopened, "a") == {1}
    assert finish(reopened, "a", 2) == Finished(applied=True, job_ended=True)
    assert check_nothing_half_saved(reopened, "a") == {1, 2}
    reopened.close()


def create_many_jobs(db_path: Path, barrier: Barrier) -> None:
    store = Store(db_path)
    barrier.wait()
    for n in range(500):
        store.create_job(new_job(f"new-{n}"), 100.0)


def count_and_finish_many_pages(db_path: Path, barrier: Barrier) -> None:
    store = Store(db_path)
    barrier.wait()
    for n in range(500):
        assert store.save_page_count(f"old-{n}", [PageSource(0, 1)], 100.0)
        assert finish(store, "a", 500 - n).applied


def test_two_processes_write_at_the_same_time(
    db_path: Path, store: Store
) -> None:
    add_job_at_vlm(store, "a", 500)
    for n in range(500):
        store.create_job(new_job(f"old-{n}"), 100.0)
    barrier = spawn.Barrier(2)
    children = [
        spawn.Process(target=target, args=(db_path, barrier))
        for target in (create_many_jobs, count_and_finish_many_pages)
    ]
    for child in children:
        child.start()
    for child in children:
        child.join()
    assert [child.exitcode for child in children] == [0, 0]
    assert len(check_nothing_half_saved(store, "a")) == 500
    assert [job.job_id for job in store.uncounted_jobs(1000)] == [
        f"new-{n}" for n in range(500)
    ]


def open_new_files(folder: Path, barrier: Barrier) -> None:
    for n in range(100):
        barrier.wait()
        Store(folder / f"{n}.db").close()


def test_two_processes_create_the_file_at_the_same_time(tmp_path: Path) -> None:
    barrier = spawn.Barrier(2, timeout=30)
    children = [
        spawn.Process(target=open_new_files, args=(tmp_path, barrier))
        for _ in range(2)
    ]
    for child in children:
        child.start()
    for child in children:
        child.join()
    assert [child.exitcode for child in children] == [0, 0]


def test_reads_do_not_stay_open(db_path: Path, store: Store) -> None:
    add_job_at_vlm(store, "a", 4)
    finish(store, "a", 1)
    finish(store, "a", 2)
    store.create_job(new_job("b"), 100.0)
    store.create_job(new_job("c"), 100.0)
    # Keep the results, so nothing is closed just because Python threw it away.
    results = [
        store.unfinished_jobs(),
        store.job_status("a"),
        store.progress(["a", "b"]),
        store.events_after("a", 0, 10),
        store.uncounted_jobs(10),
        store.ready_pages(Stage.VLM, 1000.0, 10),
        store.waiting_vlm_pages(10),
        store.layout_result("a", 2),
        store.queue_stats(Stage.VLM, 1000.0),
        store.ended_jobs(["a", "b"]),
        store.known_jobs(["a", "b"]),
    ]
    other = sqlite3.connect(db_path, timeout=0)
    busy, *_ = other.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
    other.close()
    assert busy == 0, results
    assert db_path.with_name("pipeline.db-wal").stat().st_size == 0


def test_settings(store: Store) -> None:
    def pragma(name: str) -> object:
        return store._db.execute(f"PRAGMA {name}").fetchone()[0]

    assert pragma("journal_mode") == "wal"
    assert pragma("synchronous") == 1  # NORMAL
    assert pragma("busy_timeout") == 5000
    assert pragma("cache_size") == -2000


# --- Database ---


async def test_database_runs_everything_on_one_other_thread(
    db_path: Path,
) -> None:
    db = await Database.open(db_path)
    await db.run(Store.create_job, new_job("a"), now=100.0)
    # sqlite3 itself raises if the connection is used on a thread that did not
    # open it.
    assert (
        await asyncio.gather(
            *(db.run(Store.unfinished_jobs) for _ in range(20))
        )
        == [1] * 20
    )
    assert (
        await db.run(lambda store: threading.get_ident())
        != threading.get_ident()
    )
    await db.close()
    with pytest.raises(RuntimeError):
        await db.run(Store.unfinished_jobs)


async def test_database_survives_a_failed_write(db_path: Path) -> None:
    db = await Database.open(db_path)
    await db.run(Store.create_job, new_job("a"), 100.0)
    with pytest.raises(sqlite3.IntegrityError):
        await db.run(Store.create_job, new_job("a"), 100.0)
    await db.run(Store.create_job, new_job("b"), 100.0)
    assert await db.run(Store.unfinished_jobs) == 2
    await db.close()


async def test_cancelled_caller(db_path: Path) -> None:
    """A write that is running is saved whole, one that has not started never
    runs."""
    in_transaction, go_on = threading.Event(), threading.Event()

    def pause_before_commit(sql: str) -> None:
        if sql == "COMMIT":
            in_transaction.set()
            go_on.wait(10)

    db = await Database.open(db_path)
    await db.run(
        lambda store: store._db.set_trace_callback(pause_before_commit)
    )
    running = asyncio.create_task(
        db.run(Store.create_job, new_job("running"), 100.0)
    )
    assert await asyncio.to_thread(in_transaction.wait, 10)
    queued = asyncio.create_task(
        db.run(Store.create_job, new_job("queued"), 100.0)
    )
    await asyncio.sleep(0)
    running.cancel()
    queued.cancel()
    results = await asyncio.gather(running, queued, return_exceptions=True)
    assert [type(result) for result in results] == [asyncio.CancelledError] * 2

    go_on.set()
    assert await db.run(Store.known_jobs, ["running", "queued"]) == {"running"}
    await db.run(Store.create_job, new_job("later"), 100.0)
    assert await db.run(Store.unfinished_jobs) == 2
    await db.close()


async def test_database_that_cannot_be_opened(tmp_path: Path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        await Database.open(tmp_path / "missing folder" / "pipeline.db")
