"""Takes new jobs, counts their pages and creates the page rows."""

import asyncio
import logging
import time

from ocr_pipeline.config import Settings
from ocr_pipeline.documents.render import UnreadableFile
from ocr_pipeline.documents.render_pool import RenderFailed
from ocr_pipeline.store import NewJob, PageSource, Store
from ocr_pipeline.telemetry import Stopwatch, log_context
from ocr_pipeline.worker.database import WorkerDatabase
from ocr_pipeline.worker.render_turns import Priority, RenderTurns
from ocr_pipeline.worker.uploads import delete_upload

logger = logging.getLogger(__name__)

# New jobs looked at in one poll, on top of those being counted. More simply
# wait 20 ms longer.
JOBS_PER_POLL = 50


class JobRefused(Exception):
    """The job cannot be processed. The message is shown to the client."""


class Intake:
    def __init__(
        self, settings: Settings, db: WorkerDatabase, renders: RenderTurns
    ) -> None:
        self._settings = settings
        self._max_pages = settings.limits.max_pages_per_job
        self._db = db
        self._renders = renders
        self._in_progress: set[str] = set()  # job IDs

    async def run(self) -> None:
        async with asyncio.TaskGroup() as tasks:
            while True:
                # Copied before the query, for the same reason as in
                # `PageStage._free_pages`.
                busy = frozenset(self._in_progress)
                jobs = await self._db.run(
                    Store.uncounted_jobs, len(busy) + JOBS_PER_POLL
                )
                for job in jobs:
                    if job.job_id not in busy:
                        self._in_progress.add(job.job_id)
                        tasks.create_task(self._take_in(job))
                await asyncio.sleep(self._settings.poll_interval_s)

    async def _take_in(self, job: NewJob) -> None:
        try:
            with log_context(trace_id=job.trace_id, job_id=job.job_id):
                stopwatch = Stopwatch()
                try:
                    pages = await self._list_pages(job)
                except JobRefused as refused:
                    await self._fail(job, str(refused))
                    return
                await self._db.run(
                    Store.save_page_count, job.job_id, pages, time.time()
                )
                logger.info(
                    "pages counted",
                    extra={
                        "pages": len(pages),
                        "duration_s": round(stopwatch.seconds, 3),
                    },
                )
        finally:
            self._in_progress.discard(job.job_id)

    async def _list_pages(self, job: NewJob) -> list[PageSource]:
        """All pages of all files, in order. Stops at the first problem."""
        pages: list[PageSource] = []
        # One turn for the whole job. With a turn per file, a page render would
        # get in between each time, and a job of 100 images would take seconds
        # to count.
        async with self._renders.turn(Priority.COUNT_PAGES) as pool:
            for index, file in enumerate(job.files):
                try:
                    count = await pool.count_pages(file.path)
                except (UnreadableFile, RenderFailed) as error:
                    raise JobRefused(f"{file.name}: {error}") from error
                except Exception as error:
                    # A bug. It ends this job, or the job would be tried again
                    # forever.
                    logger.exception("counting pages failed")
                    raise JobRefused(
                        f"{file.name}: The file could not be read."
                    ) from error
                if len(pages) + count > self._max_pages:
                    raise JobRefused(
                        f"The document has more than {self._max_pages} pages."
                    )
                pages += [
                    PageSource(index, file_page)
                    for file_page in range(1, count + 1)
                ]
        return pages

    async def _fail(self, job: NewJob, reason: str) -> None:
        if await self._db.run(Store.fail_job, job.job_id, reason):
            logger.warning("job failed", extra={"reason": reason})
            await delete_upload(self._settings.uploads_dir, job.job_id)
