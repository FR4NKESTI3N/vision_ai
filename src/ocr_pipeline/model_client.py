"""HTTP client for the two model APIs. It makes one call and says how it went.

When to call, how often and what to do after a failure is decided by the stages
in `worker/`.
"""

import asyncio
import math
import random
from dataclasses import dataclass
from types import TracebackType
from typing import Self
from urllib.parse import quote

import aiohttp
import orjson
from pydantic import BaseModel

from ocr_pipeline.config import EndpointSettings, LayoutSettings, VlmSettings
from ocr_pipeline.schemas import (
    HEADER_FILE_NAME,
    HEADER_FILE_PAGE,
    HEADER_IDEMPOTENCY_KEY,
    HEADER_JOB_ID,
    HEADER_PAGE_NUM,
    HEADER_TRACEPARENT,
    LayoutBlock,
    LayoutResponse,
    Stage,
    VlmResponse,
)
from ocr_pipeline.telemetry import Stopwatch, traceparent
from ocr_pipeline.worker_metrics import CALL_SECONDS, CALLS_IN_FLIGHT

# Far above a real page (a full page of table text is under 100 KB). It keeps a
# broken API from filling our memory.
MAX_RESPONSE_BYTES = 2 * 1024 * 1024

# A longer Retry-After is cut to this, so one bad header cannot stop the
# pipeline for hours.
MAX_RETRY_AFTER_S = 60.0

# Shorter than the server's own limit (5 s in uvicorn). Otherwise we could
# send a call on a connection the server is just closing, and lose an attempt
# for nothing.
KEEPALIVE_S = 4.0


@dataclass(frozen=True, slots=True)
class PageCall:
    """Which page a call is about. Sent as headers."""

    job_id: str
    page_num: int  # page inside the job, from 1
    file_name: str
    file_page: int  # page inside that file, from 1
    trace_id: str


@dataclass(frozen=True, slots=True)
class Answer[T]:
    value: T
    seconds: float


@dataclass(frozen=True, slots=True)
class RateLimited:
    retry_after_s: float | None


@dataclass(frozen=True, slots=True)
class CallFailed:
    """`reason` is one of a few fixed words, so it can be a metric label.

    They are: timeout, connection, malformed, too_large and http_<status>.
    """

    reason: str
    can_retry: bool


class ModelClient:
    """Problems with a call are returned, never raised. Only cancellation gets
    through."""

    def __init__(self, layout: LayoutSettings, vlm: VlmSettings) -> None:
        self._layout = layout
        self._vlm = vlm
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> Self:
        self._session = aiohttp.ClientSession(
            # One connection for every call the stages can have in flight. With
            # fewer, calls that already hold a rate-limit token would wait here,
            # unseen, and go out in a burst.
            connector=aiohttp.TCPConnector(
                limit=self._layout.max_in_flight + self._vlm.max_in_flight,
                keepalive_timeout=KEEPALIVE_S,
            ),
            # _send() has its own timeout. aiohttp would round 6 s up to the
            # next full second.
            timeout=aiohttp.ClientTimeout(total=None),
        )
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None

    async def layout(
        self, call: PageCall, image: bytes
    ) -> Answer[LayoutResponse] | RateLimited | CallFailed:
        headers = {**_headers(call, Stage.LAYOUT), "Content-Type": "image/jpeg"}
        return await self._call(
            Stage.LAYOUT, self._layout, headers, image, LayoutResponse
        )

    async def vlm(
        self, call: PageCall, image: bytes, blocks: list[LayoutBlock]
    ) -> Answer[VlmResponse] | RateLimited | CallFailed:
        form = aiohttp.FormData()
        form.add_field(
            "image", image, filename="page.jpg", content_type="image/jpeg"
        )
        # As text: aiohttp would give a bytes field a file name and turn it into
        # a file upload.
        blocks_json = orjson.dumps(
            [block.model_dump() for block in blocks]
        ).decode()
        form.add_field("blocks", blocks_json, content_type="application/json")
        return await self._call(
            Stage.VLM, self._vlm, _headers(call, Stage.VLM), form, VlmResponse
        )

    async def _call[M: BaseModel](
        self,
        stage: Stage,
        settings: EndpointSettings,
        headers: dict[str, str],
        data: bytes | aiohttp.FormData,
        response_model: type[M],
    ) -> Answer[M] | RateLimited | CallFailed:
        stopwatch = Stopwatch()
        with CALLS_IN_FLIGHT.labels(stage.value).track_inprogress():
            reply = await self._send(settings, headers, data)
        seconds = stopwatch.seconds

        result: Answer[M] | RateLimited | CallFailed
        match reply:
            case bytes():
                try:
                    value = response_model.model_validate(orjson.loads(reply))
                    result, outcome = Answer(value, seconds), "ok"
                except (
                    ValueError
                ):  # both invalid JSON and a pydantic ValidationError
                    result, outcome = (
                        CallFailed("malformed", can_retry=True),
                        "malformed",
                    )
            case RateLimited():
                result, outcome = reply, "rate_limited"
            case CallFailed():
                result, outcome = reply, reply.reason
        CALL_SECONDS.labels(stage.value, outcome).observe(seconds)
        return result

    async def _send(
        self,
        settings: EndpointSettings,
        headers: dict[str, str],
        data: bytes | aiohttp.FormData,
    ) -> bytes | RateLimited | CallFailed:
        """Returns the body of a 200 response, or what went wrong."""
        if self._session is None:
            raise RuntimeError("use ModelClient with 'async with'")
        try:
            # Covers everything: connecting, sending the image and reading the
            # whole answer.
            async with (
                asyncio.timeout(settings.timeout_s),
                self._session.post(
                    settings.url,
                    data=data,
                    headers=headers,
                    allow_redirects=False,
                ) as response,
            ):
                if response.status == 429:
                    return RateLimited(
                        parse_retry_after(response.headers.get("Retry-After"))
                    )
                if response.status != 200:
                    # The same request would get the same 4xx again.
                    return CallFailed(
                        f"http_{response.status}",
                        can_retry=response.status >= 500,
                    )
                body = bytearray()
                async for chunk in response.content.iter_any():
                    body += chunk
                    if len(body) > MAX_RESPONSE_BYTES:
                        return CallFailed("too_large", can_retry=True)
                return bytes(body)
        except TimeoutError:
            return CallFailed("timeout", can_retry=True)
        except (aiohttp.ClientError, OSError):
            return CallFailed("connection", can_retry=True)


def _headers(call: PageCall, stage: Stage) -> dict[str, str]:
    return {
        HEADER_JOB_ID: call.job_id,
        HEADER_PAGE_NUM: str(call.page_num),
        HEADER_FILE_NAME: quote(call.file_name, safe=""),
        HEADER_FILE_PAGE: str(call.file_page),
        # The same for every attempt, so the API can answer a repeated call
        # without new work.
        HEADER_IDEMPOTENCY_KEY: f"{call.job_id}:{call.page_num}:{stage.value}",
        HEADER_TRACEPARENT: traceparent(call.trace_id),
    }


def parse_retry_after(value: str | None) -> float | None:
    """Seconds from a Retry-After header. None if it is missing, a date or not a
    valid number."""
    try:
        seconds = float(value or "")
    except ValueError:
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return min(seconds, MAX_RETRY_AFTER_S)


def retry_delay(attempt: int, base_s: float, cap_s: float) -> float:
    """Wait before the next try, after `attempt` failures (from 1).

    Fully random, so pages that failed together do not come back together.
    """
    return random.uniform(0, min(cap_s, base_s * 2 ** (attempt - 1)))
