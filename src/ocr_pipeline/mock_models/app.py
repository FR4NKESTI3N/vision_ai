"""Mock of the two model services: rate limits, latency, failures and call
counts.

One process, one event loop. Nothing here needs a lock: state only changes
between awaits.
"""

import asyncio
import contextlib
import io
import logging
import math
import random
import time
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass, field
from typing import Any, Self
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from starlette.datastructures import UploadFile
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect

from ocr_pipeline.mock_models import answers
from ocr_pipeline.schemas import (
    HEADER_FILE_NAME,
    HEADER_FILE_PAGE,
    HEADER_IDEMPOTENCY_KEY,
    HEADER_JOB_ID,
    HEADER_PAGE_NUM,
    HEADER_TRACEPARENT,
    LayoutBlock,
    PageResult,
    Stage,
)
from ocr_pipeline.telemetry import Stopwatch, log_context, trace_id_from_header
from ocr_pipeline.testdocs.truth import parse_name, truth_page

logger = logging.getLogger(__name__)

RATE_WINDOW_S = 1.0
QUICK_FAILURE_S = (0.005, 0.030)
# Oldest dropped first. Far more than the pages that can be repeated after a
# crash.
MAX_STORED_ANSWERS = 5000  # per endpoint
MAX_COUNTED_JOBS = 1000  # per endpoint

_BLOCKS = TypeAdapter(list[LayoutBlock])


class Behaviour(BaseModel):
    """What `/control` can change for one endpoint."""

    model_config = ConfigDict(extra="forbid")

    rate_limit: int = Field(ge=0)  # calls accepted in any 1 second
    latency_min_s: float = Field(ge=0)
    latency_max_s: float = Field(ge=0)
    failure_rate: float = Field(ge=0, le=1)
    # Share of failures that never answer.
    hang_share: float = Field(default=0.2, ge=0, le=1)

    @model_validator(mode="after")
    def _latency_in_order(self) -> Self:
        if self.latency_min_s > self.latency_max_s:
            raise ValueError("latency_min_s is above latency_max_s")
        return self


DEFAULTS = {
    Stage.LAYOUT: Behaviour(
        rate_limit=100,
        latency_min_s=0.045,
        latency_max_s=0.055,
        failure_rate=0.02,
    ),
    Stage.VLM: Behaviour(
        rate_limit=10, latency_min_s=1.5, latency_max_s=3.0, failure_rate=0.05
    ),
}


class SlidingWindow:
    """At most `limit` accepted calls in any 1 second, not just in each clock
    second."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._accepted: deque[float] = deque()

    def try_accept(self, limit: int) -> float | None:
        """None if the call is accepted, otherwise the seconds until there is
        room again.

        Rejected calls do not count, so a caller that keeps trying is not locked
        out.
        """
        now = self._clock()
        while self._accepted and now - self._accepted[0] >= RATE_WINDOW_S:
            self._accepted.popleft()
        if len(self._accepted) < limit:
            self._accepted.append(now)
            return None
        if limit == 0:
            return RATE_WINDOW_S
        # The limit may just have been lowered, so more than one call may have
        # to leave first.
        return self._accepted[-limit] + RATE_WINDOW_S - now


@dataclass(slots=True)
class Counts:
    """requests = rate_limited + failed + answered + calls still open or given
    up by the caller."""

    requests: int = 0
    rate_limited: int = 0
    # 500s, calls that never get an answer, and invalid requests (4xx).
    failed: int = 0
    answered: int = 0  # 200s, with replayed ones
    # Answered with the work of an earlier call with the same key.
    replayed: int = 0
    # Answers computed, also when the caller had left by then.
    work_done: int = 0


@dataclass(frozen=True, slots=True)
class Caller:
    """From the request headers."""

    job_id: str | None
    page_num: int
    file_name: str
    file_page: int
    key: str | None


@dataclass(slots=True)
class Endpoint:
    default: Behaviour
    behaviour: Behaviour = field(init=False)
    window: SlidingWindow = field(default_factory=SlidingWindow)
    totals: Counts = field(default_factory=Counts)
    jobs: OrderedDict[str, dict[int, Counts]] = field(
        default_factory=OrderedDict
    )
    # Finished answers and work in progress, by idempotency key.
    answers: OrderedDict[str, asyncio.Task[bytes]] = field(
        default_factory=OrderedDict
    )
    # The event loop itself keeps only weak references to tasks.
    running: set[asyncio.Task[bytes]] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.behaviour = self.default

    def reset(self) -> None:
        """Back to the defaults. The window and stored answers stay: they are
        the service's."""
        self.behaviour = self.default
        self.totals = Counts()
        self.jobs.clear()

    def count(self, caller: Caller, name: str) -> None:
        targets = [self.totals]
        if caller.job_id is not None:
            if (
                caller.job_id not in self.jobs
                and len(self.jobs) >= MAX_COUNTED_JOBS
            ):
                self.jobs.popitem(last=False)
            pages = self.jobs.setdefault(caller.job_id, {})
            targets.append(pages.setdefault(caller.page_num, Counts()))
        for counts in targets:
            setattr(counts, name, getattr(counts, name) + 1)

    def start(
        self, caller: Caller, compute: Callable[[], BaseModel]
    ) -> asyncio.Task[bytes]:
        """Do the work in its own task, so it goes on when the caller
        disconnects."""
        task = asyncio.create_task(self._work(caller, compute))
        self.running.add(task)
        task.add_done_callback(self.running.discard)
        if caller.key is not None:
            self.answers[caller.key] = task
            if len(self.answers) > MAX_STORED_ANSWERS:
                # Work in progress is never dropped: its caller may still come
                # back for it.
                oldest = next(
                    (key for key, old in self.answers.items() if old.done()),
                    None,
                )
                if oldest is not None:
                    del self.answers[oldest]
        return task

    async def _work(
        self, caller: Caller, compute: Callable[[], BaseModel]
    ) -> bytes:
        try:
            await asyncio.sleep(
                random.uniform(
                    self.behaviour.latency_min_s, self.behaviour.latency_max_s
                )
            )
            answer = compute().model_dump_json().encode()
        except BaseException:
            if caller.key is not None:
                # Only finished work is stored.
                self.answers.pop(caller.key, None)
            raise
        self.count(caller, "work_done")
        return answer


# Reads and checks the body. Returns the work to do, which must not hold on to
# the image.
type Prepare = Callable[[Request, Caller], Awaitable[Callable[[], BaseModel]]]


# All others: failed.
_OUTCOMES = {200: "answered", 429: "rate_limited", 499: "caller_left"}


async def handle_logged(
    request: Request, stage: Stage, endpoint: Endpoint, prepare: Prepare
) -> Response:
    """`handle`, plus one log line per call that carries the caller's trace
    ID."""
    stopwatch = Stopwatch()
    status = 500  # unless we learn otherwise
    page = request.headers.get(HEADER_PAGE_NUM, "")
    with log_context(
        trace_id=trace_id_from_header(request.headers.get(HEADER_TRACEPARENT)),
        job_id=request.headers.get(HEADER_JOB_ID),
        page=int(page) if page.isdecimal() else page,
        stage=stage.value,
    ):
        try:
            response = await handle(request, endpoint, prepare)
            status = response.status_code
            return response
        except StarletteHTTPException as error:
            status = error.status_code
            raise
        finally:
            outcome = getattr(request.state, "outcome", None) or _OUTCOMES.get(
                status, "failed"
            )
            logger.log(
                # A spike of 429s would bury everything else. `/stats` counts
                # them.
                logging.DEBUG if status == 429 else logging.INFO,
                "model call",
                extra={
                    "outcome": outcome,
                    "status": status,
                    "duration_s": round(stopwatch.seconds, 3),
                },
            )


async def handle(
    request: Request, endpoint: Endpoint, prepare: Prepare
) -> Response:
    # Before the first await: calls count when they arrive, not when their body
    # is complete.
    wait_s = endpoint.window.try_accept(endpoint.behaviour.rate_limit)
    try:
        caller = _caller(request)
    except HTTPException:
        endpoint.totals.requests += 1
        endpoint.totals.failed += 1
        await _discard_body(request)
        raise
    endpoint.count(caller, "requests")
    try:
        if wait_s is not None:
            endpoint.count(caller, "rate_limited")
            await _discard_body(request)
            # The header takes whole seconds only.
            headers = {"Retry-After": str(max(1, math.ceil(wait_s)))}
            return JSONResponse({"detail": "rate limit exceeded"}, 429, headers)
        try:
            compute = await prepare(request, caller)
        except StarletteHTTPException:
            # Starlette's own class: its form parser raises it too.
            endpoint.count(caller, "failed")
            await _discard_body(request)
            raise
    except ClientDisconnect:
        return Response(status_code=499)  # nobody is there to read it

    # No await from here until the task is stored, or two equal calls could both
    # do the work.
    task = endpoint.answers.get(caller.key) if caller.key is not None else None
    replayed = task is not None
    if task is None:
        if random.random() < endpoint.behaviour.failure_rate:
            return await _fail(request, endpoint, caller)
        task = endpoint.start(caller, compute)

    gone = asyncio.create_task(_caller_gone(request))
    try:
        await asyncio.wait({task, gone}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        gone.cancel()
    if not task.done():
        return Response(status_code=499)
    answer = task.result()
    endpoint.count(caller, "answered")
    if replayed:
        endpoint.count(caller, "replayed")
        request.state.outcome = "replayed"
    return Response(answer, media_type="application/json")


async def _fail(
    request: Request, endpoint: Endpoint, caller: Caller
) -> Response:
    """Nothing is stored under the key, so a retry starts from scratch."""
    endpoint.count(caller, "failed")
    if random.random() < endpoint.behaviour.hang_share:
        # The caller only left because we never answered.
        request.state.outcome = "failed"
        await _caller_gone(request)
        return Response(status_code=499)
    await asyncio.sleep(random.uniform(*QUICK_FAILURE_S))
    return JSONResponse({"detail": "simulated model failure"}, 500)


async def _caller_gone(request: Request) -> None:
    """Returns when the caller closes the connection. The body must have been
    read."""
    while (await request.receive())["type"] != "http.disconnect":
        pass


async def _discard_body(request: Request) -> None:
    """Read what is left without keeping it, so the connection can be used
    again."""
    # RuntimeError: it was already read completely.
    with contextlib.suppress(RuntimeError, ClientDisconnect):
        async for _ in request.stream():
            pass


def _caller(request: Request) -> Caller:
    headers = request.headers
    try:
        page_num = int(headers.get(HEADER_PAGE_NUM, "1"))
        file_page = int(headers.get(HEADER_FILE_PAGE, "1"))
    except ValueError:
        raise HTTPException(400, "page headers must be whole numbers") from None
    return Caller(
        job_id=headers.get(HEADER_JOB_ID),
        page_num=page_num,
        file_name=unquote(headers.get(HEADER_FILE_NAME, "")),
        file_page=file_page,
        key=headers.get(HEADER_IDEMPOTENCY_KEY),
    )


def _truth(caller: Caller) -> PageResult | None:
    """None for a file we did not generate."""
    spec = parse_name(caller.file_name)
    if spec is None:
        return None
    try:
        return truth_page(spec, caller.file_page)
    except ValueError as error:
        raise HTTPException(400, str(error)) from None


def _image_size(data: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(data)) as image:  # reads the header only
            return image.size
    except (OSError, Image.DecompressionBombError):
        raise HTTPException(400, "the image cannot be read") from None


async def _prepare_layout(
    request: Request, caller: Caller
) -> Callable[[], BaseModel]:
    width, height = _image_size(await request.body())
    truth = _truth(caller)
    if truth is None:
        return lambda: answers.made_up_layout(width, height)
    return lambda: answers.layout_answer(
        truth, caller.file_name, caller.file_page
    )


async def _prepare_vlm(
    request: Request, caller: Caller
) -> Callable[[], BaseModel]:
    async with request.form() as form:
        image, blocks_json = form.get("image"), form.get("blocks")
        if not isinstance(image, UploadFile):
            raise HTTPException(400, "part 'image' must be a file")
        _image_size(await image.read())
        if isinstance(blocks_json, UploadFile):
            blocks_json = (await blocks_json.read()).decode(errors="replace")
    try:
        blocks = _BLOCKS.validate_json(blocks_json or "")
    except ValidationError:
        raise HTTPException(
            400, "part 'blocks' must be a JSON list of layout blocks"
        ) from None
    truth = _truth(caller)
    if truth is None:
        return lambda: answers.made_up_vlm(blocks)
    return lambda: answers.vlm_answer(
        truth, blocks, caller.file_name, caller.file_page
    )


class ControlRequest(BaseModel):
    """Only the fields that should change."""

    model_config = ConfigDict(extra="forbid")

    layout: dict[str, float] = {}
    vlm: dict[str, float] = {}


def create_app() -> FastAPI:
    app = FastAPI(title="Mock models")
    endpoints = {
        stage: Endpoint(default) for stage, default in DEFAULTS.items()
    }

    def current() -> dict[str, Behaviour]:
        return {
            stage.value: endpoint.behaviour
            for stage, endpoint in endpoints.items()
        }

    @app.post("/v1/predict/layout")
    async def layout(request: Request) -> Response:
        return await handle_logged(
            request, Stage.LAYOUT, endpoints[Stage.LAYOUT], _prepare_layout
        )

    @app.post("/v1/predict/vlm")
    async def vlm(request: Request) -> Response:
        return await handle_logged(
            request, Stage.VLM, endpoints[Stage.VLM], _prepare_vlm
        )

    @app.post("/control")
    async def control(change: ControlRequest) -> dict[str, Behaviour]:
        changes = {Stage.LAYOUT: change.layout, Stage.VLM: change.vlm}
        try:
            # Check everything first, so an invalid request changes nothing.
            updated = {
                stage: Behaviour.model_validate(
                    {**endpoints[stage].behaviour.model_dump(), **fields}
                )
                for stage, fields in changes.items()
            }
        except ValidationError as error:
            detail = error.errors(include_url=False, include_context=False)
            raise HTTPException(422, detail) from None
        for stage, behaviour in updated.items():
            endpoints[stage].behaviour = behaviour
        return current()

    @app.post("/control/reset")
    async def reset() -> dict[str, Behaviour]:
        for endpoint in endpoints.values():
            endpoint.reset()
        return current()

    @app.get("/stats")
    async def stats(job_id: str | None = None) -> dict[str, Any]:
        """`totals` covers all jobs. `pages` covers the given job, by page
        number in the job."""
        return {
            stage.value: {
                "totals": asdict(endpoint.totals),
                "pages": {
                    str(page): asdict(counts)
                    for page, counts in sorted(
                        endpoint.jobs.get(job_id or "", {}).items()
                    )
                },
            }
            for stage, endpoint in endpoints.items()
        }

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app
