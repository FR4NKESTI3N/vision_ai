"""The two stages, layout and VLM. Each takes pages from its queue in the
database and calls its model API.

Four things limit a stage:
- slots: pages being worked on, and so images in memory
- render turns: CPU
- the throttle: calls per second
- the circuit breaker (VLM only): no calls at all while the API is down
"""

import asyncio
import logging
import random
import sqlite3
import time
from abc import ABC, abstractmethod

from ocr_pipeline.breaker import BreakerState, CircuitBreaker
from ocr_pipeline.config import EndpointSettings, Settings
from ocr_pipeline.documents import assemble
from ocr_pipeline.documents.render import RenderedPage
from ocr_pipeline.documents.render_pool import RenderFailed
from ocr_pipeline.model_client import (
    Answer,
    CallFailed,
    ModelClient,
    PageCall,
    RateLimited,
    retry_delay,
)
from ocr_pipeline.schemas import FinalStatus, LayoutResult, PageResult, Stage
from ocr_pipeline.store import ReadyPage, Store
from ocr_pipeline.telemetry import Stopwatch, log_context
from ocr_pipeline.throttle import Throttle
from ocr_pipeline.worker.database import WorkerDatabase
from ocr_pipeline.worker.render_turns import Priority, RenderTurns
from ocr_pipeline.worker.uploads import delete_upload
from ocr_pipeline.worker_metrics import (
    PAGES,
    RATE_LIMITED,
    RENDER_SECONDS,
    RETRIES,
)

logger = logging.getLogger(__name__)

# The probe is a random page out of this many.
PROBE_CHOICES = 20
# Pages read at once when a long outage ends in downgrading all waiting pages.
DEGRADE_BATCH = 100
# The API is up but refuses this page: bad request, too large, cannot be
# processed.
PAGE_REFUSED = {"http_400", "http_413", "http_422"}

type PageKey = tuple[str, int]  # job ID, page number
# The answer is already in the form we save: JSON.
type Reply = Answer[bytes] | RateLimited | CallFailed


def key_of(page: ReadyPage) -> PageKey:
    return page.job_id, page.page_num


class PageStage[Inputs](ABC):
    """The loop and the rules that both stages share.

    `Inputs` is what a model call needs besides the image: nothing, or the
    layout result.

    Which pages are being worked on is only known in memory. After a crash they
    are still in their queue in the database, so they are simply taken again.
    """

    def __init__(
        self,
        stage: Stage,
        endpoint: EndpointSettings,
        settings: Settings,
        db: WorkerDatabase,
        renders: RenderTurns,
        client: ModelClient,
    ) -> None:
        self.stage = stage
        self.throttle = Throttle(stage.value, endpoint, settings.throttle)
        self._endpoint = endpoint
        self._settings = settings
        self._db = db
        self._renders = renders
        self._client = client
        self._slots = asyncio.Semaphore(endpoint.max_in_flight)
        self._in_progress: set[PageKey] = set()

    # --- What differs between the stages ---

    @abstractmethod
    async def _load_inputs(self, page: ReadyPage) -> Inputs:
        """Read from the database what the call needs besides the image."""

    @abstractmethod
    async def _call(
        self, page: ReadyPage, image: RenderedPage, inputs: Inputs
    ) -> Reply:
        """Make one model call. It is sent at once, without waiting for anything
        else."""

    @abstractmethod
    async def _save(self, page: ReadyPage, answer: bytes) -> None:
        """Save a good answer and move the page on."""

    @abstractmethod
    async def _give_up(self, page: ReadyPage, error: str) -> None:
        """Finish a page that has no attempts left."""

    # --- The loop ---

    async def run(self) -> None:
        """Runs until cancelled. A database error in a page task ends it too,
        with that error."""
        async with asyncio.TaskGroup() as tasks:
            while True:
                # First the slot, then the page: the queue is only read when
                # there is room.
                await self._slots.acquire()
                page = await self._next_page()
                # No `await` from here to the end of the loop, so nothing can
                # get lost in between.
                self._in_progress.add(key_of(page))
                tasks.create_task(self._run_page(page))

    async def _next_page(self) -> ReadyPage:
        while True:
            page = await self._take_page()
            if page is not None:
                return page
            await asyncio.sleep(self._settings.poll_interval_s)

    async def _take_page(self) -> ReadyPage | None:
        """The next page to work on, if there is one right now."""
        pages = await self._free_pages(limit=1)
        return pages[0] if pages else None

    async def _free_pages(self, limit: int) -> list[ReadyPage]:
        """Up to `limit` ready pages that no task is working on, in queue order.

        `busy` must be copied before the query. A page can finish while the
        query result is on its way to us. The result then still lists the page
        as waiting, but it has already left `_in_progress`, and checking against
        that would call the model a second time. Such a page is skipped here,
        and the next query shows its new state. The other way round is safe:
        only this loop starts tasks, so no page becomes busy during the query.
        """
        busy = frozenset(self._in_progress)
        pages = await self._db.run(
            Store.ready_pages, self.stage, time.time(), len(busy) + limit
        )
        return [page for page in pages if key_of(page) not in busy][:limit]

    # --- One page ---

    async def _run_page(self, page: ReadyPage) -> None:
        """Whatever goes wrong here stays with this page. Only database errors
        get out."""
        try:
            with log_context(
                trace_id=page.trace_id,
                job_id=page.job_id,
                page=page.page_num,
                stage=self.stage.value,
                attempt=page.attempts + 1,
            ):
                try:
                    await self._process(page)
                except sqlite3.Error:
                    raise
                except Exception:
                    logger.exception("unexpected error in a page task")
                    await self._attempt_failed(
                        page, "internal", "Internal error."
                    )
        finally:
            self._in_progress.discard(key_of(page))
            self._slots.release()

    async def _process(self, page: ReadyPage) -> None:
        stopwatch = Stopwatch()
        try:
            reply = await self._render_and_call(page)
        except RenderFailed as error:
            await self._attempt_failed(page, "render", str(error))
            return
        if reply is None:
            # Not sent. The page is still in its queue, with the same attempts.
            return
        if isinstance(reply, Answer):
            durations = {
                "duration_s": round(stopwatch.seconds, 3),
                "call_s": round(reply.seconds, 3),
            }
            logger.info("model answered", extra=durations)
        await self._handle(page, reply)

    async def _render_and_call(self, page: ReadyPage) -> Reply | None:
        """The image only exists inside this method, so it is freed before
        anything is saved.

        The token comes last. If rendering or reading came after it, calls would
        go out later than the throttle planned, and could bunch up into a 429.
        """
        inputs = await self._load_inputs(page)
        async with self._renders.turn(Priority.RENDER_PAGE) as pool:
            with RENDER_SECONDS.labels(self.stage.value).time():
                image = await pool.render(
                    page.file.path, page.file_page, self._endpoint.dpi
                )
        await self.throttle.acquire()
        if not self._may_call(page):
            return None
        return await self._call(page, image, inputs)

    def _may_call(self, page: ReadyPage) -> bool:
        """Asked right before the call, since rendering and the token can take
        seconds."""
        return True

    async def _handle(self, page: ReadyPage, reply: Reply) -> None:
        match reply:
            case Answer(answer, seconds):
                self.throttle.on_latency(seconds)
                await self._save(page, answer)
            case RateLimited(retry_after_s):
                # Our pace was wrong, not the page. It stays in its queue as it
                # is. It cannot come back in a tight loop, because every new try
                # has to wait for a token.
                RATE_LIMITED.labels(self.stage.value).inc()
                self.throttle.on_rate_limited(retry_after_s)
            case CallFailed(reason, can_retry):
                if reason == "timeout":
                    self.throttle.on_latency(self._endpoint.timeout_s)
                await self._attempt_failed(
                    page,
                    reason,
                    f"The {self.stage.value} model call failed: {reason}.",
                    can_retry,
                )

    async def _attempt_failed(
        self, page: ReadyPage, reason: str, error: str, can_retry: bool = True
    ) -> None:
        """`reason` is a metric label, `error` is shown to the client."""
        RETRIES.labels(self.stage.value, reason).inc()
        failed_attempts = page.attempts + 1
        if not can_retry or failed_attempts >= self._endpoint.max_attempts:
            logger.warning("giving up on page", extra={"reason": error})
            await self._give_up(page, error)
            return
        delay_s = retry_delay(
            failed_attempts,
            self._endpoint.retry_base_s,
            self._settings.throttle.retry_delay_cap_s,
        )
        logger.warning(
            "attempt failed",
            extra={"reason": error, "retry_in_s": round(delay_s, 3)},
        )
        # The page waits in the database, not here, so it does not hold a slot.
        await self._db.run(
            Store.retry_page,
            page.job_id,
            page.page_num,
            self.stage,
            time.time() + delay_s,
            error,
        )

    async def _finish(
        self,
        page: ReadyPage,
        status: FinalStatus,
        result: bytes,
        error: str | None,
    ) -> None:
        """Save the final result. With the last page the job ends and its files
        are deleted."""
        finished = await self._db.run(
            Store.finish_page,
            page.job_id,
            page.page_num,
            self.stage,
            status,
            result,
            error,
        )
        if not finished.applied:
            logger.info("late result dropped, the page was already final")
            return
        PAGES.labels(status).inc()
        if finished.job_ended:
            logger.info("job completed")
            await delete_upload(self._settings.uploads_dir, page.job_id)


class LayoutStage(PageStage[None]):
    def __init__(
        self,
        settings: Settings,
        db: WorkerDatabase,
        renders: RenderTurns,
        client: ModelClient,
    ) -> None:
        super().__init__(
            Stage.LAYOUT, settings.layout, settings, db, renders, client
        )

    async def _load_inputs(self, page: ReadyPage) -> None:
        return None

    async def _call(
        self, page: ReadyPage, image: RenderedPage, inputs: None
    ) -> Reply:
        reply = await self._client.layout(_page_call(page), image.jpeg)
        if not isinstance(reply, Answer):
            return reply
        layout = assemble.layout_result(
            page.page_num, reply.value, image.width, image.height
        )
        return Answer(_to_json(layout), reply.seconds)

    async def _save(self, page: ReadyPage, answer: bytes) -> None:
        await self._db.run(
            Store.save_layout, page.job_id, page.page_num, answer, time.time()
        )

    async def _give_up(self, page: ReadyPage, error: str) -> None:
        await self._finish(
            page, "failed", _to_json(assemble.failed_page(page.page_num)), error
        )


class VlmStage(PageStage[LayoutResult]):
    """Adds the circuit breaker, and the fallback to the layout result."""

    def __init__(
        self,
        settings: Settings,
        db: WorkerDatabase,
        renders: RenderTurns,
        client: ModelClient,
    ) -> None:
        super().__init__(Stage.VLM, settings.vlm, settings, db, renders, client)
        self.breaker = CircuitBreaker(settings.breaker)
        # The page that tests if the API is back.
        self._probe: PageKey | None = None
        # Set by a failed probe, handled by the loop.
        self._outage_too_long = False

    async def _load_inputs(self, page: ReadyPage) -> LayoutResult:
        saved = await self._db.run(
            Store.layout_result, page.job_id, page.page_num
        )
        return LayoutResult.model_validate_json(saved)

    async def _call(
        self, page: ReadyPage, image: RenderedPage, inputs: LayoutResult
    ) -> Reply:
        reply = await self._client.vlm(
            _page_call(page), image.jpeg, inputs.blocks
        )
        if not isinstance(reply, Answer):
            return reply
        result = assemble.full_page(page.page_num, inputs, reply.value)
        return Answer(_to_json(result), reply.seconds)

    async def _save(self, page: ReadyPage, answer: bytes) -> None:
        await self._finish(page, "done", answer, None)

    async def _give_up(self, page: ReadyPage, error: str) -> None:
        try:
            layout = await self._load_inputs(page)
        except (LookupError, ValueError):
            # Nothing to fall back to. Raising here would end the worker, and
            # again after every restart.
            logger.exception("the saved layout result cannot be read")
            failed = assemble.failed_page(page.page_num)
            await self._finish(page, "failed", _to_json(failed), error)
            return
        result = assemble.degraded_page(page.page_num, layout)
        await self._finish(page, "degraded", _to_json(result), error)

    # --- Circuit breaker ---

    async def _take_page(self) -> ReadyPage | None:
        if self._outage_too_long:
            self._outage_too_long = False
            await self._degrade_waiting_pages()
        if self.breaker.state is BreakerState.CLOSED:
            return await super()._take_page()
        # Not always the first page: if that one can never succeed, the breaker
        # would stay open although the API is back.
        pages = await self._free_pages(limit=PROBE_CHOICES)
        if not pages or not self.breaker.try_probe():
            return None
        page = random.choice(pages)
        self._probe = key_of(page)
        logger.info(
            "probing the VLM",
            extra={"job_id": page.job_id, "page": page.page_num},
        )
        return page

    def _may_call(self, page: ReadyPage) -> bool:
        return (
            self.breaker.state is BreakerState.CLOSED
            or key_of(page) == self._probe
        )

    async def _process(self, page: ReadyPage) -> None:
        try:
            await super()._process(page)
        finally:
            if key_of(page) == self._probe:
                self._probe = None
                # For a probe that told us nothing: a 429, a refused page, a
                # render failure or an exception.
                self.breaker.cancel_probe()

    async def _handle(self, page: ReadyPage, reply: Reply) -> None:
        """Tell the breaker first, but not about a 429 or a refused page. The
        API is up then, and one bad document must not stop the calls for all
        others."""
        is_probe = key_of(page) == self._probe
        match reply:
            case Answer():
                if self.breaker.on_success(probe=is_probe):
                    logger.info("breaker closed, the VLM is back")
                    self.throttle.restart_at_half_rate()
            case CallFailed(reason, can_retry) if reason not in PAGE_REFUSED:
                if self.breaker.on_failure(probe=is_probe):
                    logger.error(
                        "breaker opened, no VLM calls until a probe succeeds"
                    )
                if is_probe:
                    logger.warning("probe failed", extra={"reason": reason})
                    self._outage_too_long = self.breaker.outage_exceeded()
                    if can_retry:
                        # No attempt used: the API is down, the page is fine.
                        return
        await super()._handle(page, reply)

    async def _degrade_waiting_pages(self) -> None:
        """The VLM has been down for too long: finish all its pages with the
        layout result.

        Runs inside the loop, so no page can be taken or probed until it is
        done. It also covers pages of old calls that are still open. Their late
        answers are dropped by the store.
        One page at a time, so that other database calls get their turn in
        between.
        """
        count = 0
        while pages := await self._db.run(
            Store.waiting_vlm_pages, DEGRADE_BATCH
        ):
            for page in pages:
                with log_context(
                    trace_id=page.trace_id,
                    job_id=page.job_id,
                    page=page.page_num,
                ):
                    await self._give_up(
                        page, "The VLM has been unavailable for too long."
                    )
            count += len(pages)
        logger.error(
            "VLM outage over the limit, waiting pages degraded",
            extra={"pages": count},
        )


def _page_call(page: ReadyPage) -> PageCall:
    return PageCall(
        page.job_id,
        page.page_num,
        page.file.name,
        page.file_page,
        page.trace_id,
    )


def _to_json(result: LayoutResult | PageResult) -> bytes:
    return result.model_dump_json().encode()
