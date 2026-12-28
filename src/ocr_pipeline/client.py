"""Small client for the api. Used by the benchmark, the tests and the crash
script."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import aiohttp
import orjson

from ocr_pipeline.schemas import EventType

logger = logging.getLogger(__name__)

RECONNECT_DELAY_S = 0.5
# Connections in a row that brought no event; enough for a restart of the api.
MAX_FAILURES = 20
# The server sends something at least every 15 s, so after this time the
# connection is dead.
MAX_SILENCE_S = 45.0

_LAST_EVENTS = (EventType.JOB_COMPLETED, EventType.JOB_FAILED)


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status


@dataclass(frozen=True, slots=True)
class StreamEvent:
    type: EventType
    seq: int | None  # None for stream_started
    data: dict[str, Any]
    received_at: float  # time.monotonic()


class PageAssembler:
    """Puts pages back in order. Holds the ones that arrive before an earlier
    page.

    Degraded and failed pages count like any other, so they never hold up the
    rest.
    """

    def __init__(self) -> None:
        self._next_page = 1
        self._held: dict[int, dict[str, Any]] = {}

    def add(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        """Takes the data of a `page_completed` event. Returns those that can be
        shown now."""
        self._held[event["page_num"]] = event
        ready = []
        while self._next_page in self._held:
            ready.append(self._held.pop(self._next_page))
            self._next_page += 1
        return ready


class PipelineClient:
    """Use as `async with PipelineClient(url) as client`."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    async def __aenter__(self) -> Self:
        self._session = aiohttp.ClientSession(
            # Every open stream holds a connection.
            connector=aiohttp.TCPConnector(limit=0),
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=10),
        )
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._session.close()

    async def submit(
        self, files: list[Path], *, wait_if_full: bool = False
    ) -> str:
        """Upload one PDF or several images. Returns the job ID.

        With `wait_if_full`, a 429 is not an error: we try again after the time
        the server asks for.
        """
        while True:
            opened = await asyncio.to_thread(
                lambda: [path.open("rb") for path in files]
            )
            try:
                # Names in any script stay readable.
                form = aiohttp.FormData(quote_fields=False)
                for path, file in zip(files, opened, strict=True):
                    # Read while it is sent.
                    form.add_field("files", file, filename=path.name)
                # expect100: the server can refuse before we send the files.
                async with self._session.post(
                    f"{self._base_url}/v1/jobs", data=form, expect100=True
                ) as response:
                    if response.status != 429 or not wait_if_full:
                        return str((await _json(response))["job_id"])
                    delay = float(response.headers["Retry-After"])
            finally:
                for file in opened:
                    file.close()
            await asyncio.sleep(delay)

    async def events(
        self, job_id: str, last_seq: int = 0
    ) -> AsyncIterator[StreamEvent]:
        """All events after `last_seq`, each one once. Ends after the job's last
        event.

        After a dropped connection it continues where it was. The server sends
        `stream_started` on every connection, but only the first one is passed
        on.
        """
        started = False
        failures = 0
        while True:
            try:
                async with self._session.get(
                    f"{self._base_url}/v1/jobs/{job_id}/events",
                    headers={"Last-Event-ID": str(last_seq)},
                    timeout=aiohttp.ClientTimeout(
                        sock_connect=10, sock_read=MAX_SILENCE_S
                    ),
                ) as response:
                    if response.status == 204:
                        return
                    if response.status < 500:
                        await _check(response)
                        async for event in _read_events(response.content):
                            failures = 0
                            if event.seq is None:
                                if started:
                                    continue
                                started = True
                            elif event.seq <= last_seq:
                                continue
                            else:
                                last_seq = event.seq
                            yield event
                            if event.type in _LAST_EVENTS:
                                return
            except (aiohttp.ClientError, TimeoutError) as error:
                logger.warning(
                    "stream dropped",
                    extra={"job_id": job_id, "reason": repr(error)},
                )
            failures += 1
            if failures == MAX_FAILURES:
                raise ConnectionError(f"Gave up on the stream of job {job_id}.")
            await asyncio.sleep(RECONNECT_DELAY_S)

    async def job(self, job_id: str) -> dict[str, Any]:
        async with self._session.get(
            f"{self._base_url}/v1/jobs/{job_id}"
        ) as response:
            return await _json(response)

    async def evaluate(
        self, output: dict[str, Any], ground_truth: dict[str, Any]
    ) -> dict[str, Any]:
        body = orjson.dumps({"output": output, "ground_truth": ground_truth})
        async with self._session.post(
            f"{self._base_url}/evaluate", data=body
        ) as response:
            return await _json(response)


async def _check(response: aiohttp.ClientResponse) -> None:
    if response.status >= 400:
        raise ApiError(response.status, await response.text())


async def _json(response: aiohttp.ClientResponse) -> dict[str, Any]:
    await _check(response)
    answer: dict[str, Any] = orjson.loads(await response.read())
    return answer


async def _read_events(
    content: aiohttp.StreamReader,
) -> AsyncIterator[StreamEvent]:
    """Parse the SSE format as our server writes it.

    Not line by line: aiohttp refuses lines over 128 KB, and a page result can
    be longer.
    """
    buffer = b""
    async for chunk in content.iter_any():
        received_at = time.monotonic()
        *messages, buffer = (buffer + chunk).split(b"\n\n")
        for message in messages:
            if message.startswith(b":"):  # keepalive
                continue
            fields = dict(line.split(b": ", 1) for line in message.split(b"\n"))
            yield StreamEvent(
                type=EventType(fields[b"event"].decode()),
                seq=int(fields[b"id"]) if b"id" in fields else None,
                data=orjson.loads(fields[b"data"]),
                received_at=received_at,
            )
