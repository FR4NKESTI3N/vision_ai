"""Starts the worker, keeps its loops running and stops it."""

import asyncio
import contextlib
import fcntl
import logging
import signal
import sys
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol

import uvloop
from aiohttp import web
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from ocr_pipeline.config import Settings
from ocr_pipeline.documents.render_pool import RenderPool
from ocr_pipeline.model_client import ModelClient
from ocr_pipeline.store import Database, Store
from ocr_pipeline.telemetry import configure_logging, track_memory
from ocr_pipeline.worker.database import WorkerDatabase
from ocr_pipeline.worker.intake import Intake
from ocr_pipeline.worker.render_turns import RenderTurns
from ocr_pipeline.worker.stages import LayoutStage, VlmStage
from ocr_pipeline.worker.uploads import delete_uploads_of_ended_jobs
from ocr_pipeline.worker_metrics import (
    BREAKER_STATE,
    QUEUE_DEPTH,
    SEND_RATE,
    WORKER_LAG,
)

logger = logging.getLogger(__name__)

LOCK_RETRY_S = 0.5
METRICS_INTERVAL_S = 1.0


def main() -> None:
    settings = Settings()
    configure_logging("worker", settings.log_level)
    try:
        asyncio.run(
            _run_until_signal(settings), loop_factory=uvloop.new_event_loop
        )
    except Exception:
        # Half a worker would be worse than none: leave, and let Docker start a
        # new one.
        logger.critical("worker crashed", exc_info=True)
        sys.exit(1)


async def _run_until_signal(settings: Settings) -> None:
    """A signal cancels the worker wherever it is. No state needs saving: a page
    that is not final is still in its queue in the database.
    """
    loop = asyncio.get_running_loop()
    worker = asyncio.create_task(run_worker(settings))
    for signal_number in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signal_number, worker.cancel)
    try:
        await worker
    except asyncio.CancelledError:
        logger.info("worker stopped")


async def run_worker(settings: Settings) -> None:
    """Runs until it is cancelled or something breaks."""
    await asyncio.to_thread(
        settings.uploads_dir.mkdir, parents=True, exist_ok=True
    )
    health = {"status": "waiting for another worker to stop"}
    # Closed in reverse order: first the loops with their page tasks, then what
    # they use.
    async with (
        _http_server(settings, health),
        _worker_lock(settings.worker_lock_path),
        _closing(await Database.open(settings.db_path)) as database,
        _closing(
            RenderPool(settings.render, settings.limits.max_image_side_px)
        ) as pool,
        ModelClient(settings.layout, settings.vlm) as client,
    ):
        db = WorkerDatabase(database)
        await delete_uploads_of_ended_jobs(db, settings.uploads_dir)
        await pool.warm_up()

        renders = RenderTurns(pool, settings.render.processes)
        intake = Intake(settings, db, renders)
        layout = LayoutStage(settings, db, renders, client)
        vlm = VlmStage(settings, db, renders, client)

        # None of these ever returns. If one fails, the group cancels the others
        # and raises.
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(intake.run())
            tasks.create_task(layout.run())
            tasks.create_task(vlm.run())
            tasks.create_task(_update_metrics(db, layout, vlm))
            tasks.create_task(track_memory("worker"))
            health["status"] = "ok"
            logger.info("worker started")


@contextlib.asynccontextmanager
async def _worker_lock(path: Path) -> AsyncIterator[None]:
    """Wait until no other worker runs. Two would call the models twice for the
    same page.

    The operating system frees the lock when the process dies, also after a
    SIGKILL.
    """
    with path.open("w") as file:
        waiting = False
        while True:
            try:
                # Without LOCK_NB this would block a thread, and a signal could
                # not stop us.
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waiting:
                    waiting = True
                    logger.warning(
                        "another worker is running, waiting for it to stop"
                    )
                await asyncio.sleep(LOCK_RETRY_S)
        yield  # closing the file frees the lock


class _Closable(Protocol):
    async def close(self) -> None: ...


@contextlib.asynccontextmanager
async def _closing[T: _Closable](resource: T) -> AsyncIterator[T]:
    try:
        yield resource
    finally:
        await resource.close()


@contextlib.asynccontextmanager
async def _http_server(
    settings: Settings, health: dict[str, str]
) -> AsyncIterator[None]:
    """`/metrics` and `/healthz`. Healthy means that the event loop still
    answers."""

    async def metrics(request: web.Request) -> web.Response:
        return web.Response(
            body=generate_latest(),
            headers={"Content-Type": CONTENT_TYPE_LATEST},
        )

    async def healthz(request: web.Request) -> web.Response:
        return web.json_response(health)

    app = web.Application()
    app.add_routes([web.get("/metrics", metrics), web.get("/healthz", healthz)])
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
    await runner.setup()
    try:
        await web.TCPSite(runner, settings.host, settings.worker_port).start()
        yield
    finally:
        await runner.cleanup()


async def _update_metrics(
    db: WorkerDatabase, layout: LayoutStage, vlm: VlmStage
) -> None:
    while True:
        for stage in (layout, vlm):
            queue = await db.run(Store.queue_stats, stage.stage, time.time())
            QUEUE_DEPTH.labels(stage.stage.value).set(queue.depth)
            WORKER_LAG.labels(stage.stage.value).set(queue.lag_s)
            SEND_RATE.labels(stage.stage.value).set(stage.throttle.rate)
        BREAKER_STATE.labels(vlm.stage.value).set(vlm.breaker.state)
        await asyncio.sleep(METRICS_INTERVAL_S)
