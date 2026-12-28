"""Event streams: one database poll for all of them, and nothing kept per client
but a position."""

import asyncio
import contextlib
import logging
from collections import defaultdict
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import orjson
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from ocr_pipeline.api.metrics import EVENTS_SENT, OPEN_STREAMS
from ocr_pipeline.schemas import EventType, JobState
from ocr_pipeline.store import Database, Event, JobProgress, Store

logger = logging.getLogger(__name__)

# Events read at once. All that a slow client holds in our memory, next to the
# socket buffer.
BATCH_SIZE = 10
PAUSE_AFTER_ERROR_S = 1.0

KEEPALIVE = b": keepalive\n\n"
_LAST_EVENTS = (EventType.JOB_COMPLETED, EventType.JOB_FAILED)


class Listener:
    """The newest known progress of one job, for one stream."""

    def __init__(self, progress: JobProgress) -> None:
        self.progress = progress
        self._changed = asyncio.Event()

    def update(self, progress: JobProgress) -> None:
        # Nothing else about a job changes without a new event.
        if (progress.last_seq, progress.total_pages) != (
            self.progress.last_seq,
            self.progress.total_pages,
        ):
            self.progress = progress
            self._changed.set()

    def wake(self) -> None:
        self._changed.set()

    async def wait(self, timeout_s: float) -> bool:
        """Wait for a change since the last wait. False if there was none in
        that time.

        A change that comes between two waits is not lost: it leaves the event
        set, and the next wait returns at once.
        """
        try:
            async with asyncio.timeout(timeout_s):
                await self._changed.wait()
        except TimeoutError:
            return False
        self._changed.clear()
        return True


class Streams:
    def __init__(
        self, db: Database, poll_interval_s: float, keepalive_s: float
    ) -> None:
        self._db = db
        self._poll_interval_s = poll_interval_s
        self._keepalive_s = keepalive_s
        self._listeners: defaultdict[str, set[Listener]] = defaultdict(set)
        self._has_listeners = asyncio.Event()
        self._stopping = False

    async def poll(self) -> None:
        """Background task: one query for all jobs with a listener, and none
        without listeners."""
        while True:
            await self._has_listeners.wait()
            pause = self._poll_interval_s
            try:
                jobs = await self._db.run(Store.progress, list(self._listeners))
            except Exception:
                logger.exception("could not read the progress of jobs")
                pause = PAUSE_AFTER_ERROR_S
            else:
                for job_id, progress in jobs.items():
                    for listener in self._listeners.get(job_id, ()):
                        listener.update(progress)
            await asyncio.sleep(pause)

    def stop(self) -> None:
        """End all streams. Clients reconnect and continue after the last event
        they got."""
        self._stopping = True
        for listeners in self._listeners.values():
            for listener in listeners:
                listener.wake()

    @contextlib.contextmanager
    def _listen(self, progress: JobProgress) -> Iterator[Listener]:
        listener = Listener(progress)
        self._listeners[progress.job_id].add(listener)
        self._has_listeners.set()
        OPEN_STREAMS.inc()
        try:
            yield listener
        finally:
            OPEN_STREAMS.dec()
            self._listeners[progress.job_id].discard(listener)
            if not self._listeners[progress.job_id]:
                del self._listeners[progress.job_id]
            if not self._listeners:
                self._has_listeners.clear()

    async def events(
        self, progress: JobProgress, last_seq: int
    ) -> AsyncGenerator[bytes]:
        """All events of a job after `last_seq`, as SSE. Ends after the job's
        last event.

        The next batch is read only when the client has taken this one. No read
        stays open while we send, because that would keep SQLite from trimming
        its write-ahead log.
        """
        job_id = progress.job_id
        started = False
        with self._listen(progress) as listener:
            while not self._stopping:
                progress = listener.progress
                if not started and progress.total_pages is not None:
                    started = True
                    yield _stream_started(progress)
                if progress.last_seq > last_seq:
                    batch = await self._db.run(
                        Store.events_after, job_id, last_seq, BATCH_SIZE
                    )
                    for event in batch:
                        yield await self._format(event, progress)
                        last_seq = event.seq
                        if event.type in _LAST_EVENTS:
                            return
                elif progress.state is not JobState.PROCESSING:
                    # The client asked for events after the job's last one.
                    return
                elif not await listener.wait(self._keepalive_s):
                    yield KEEPALIVE

    async def _format(self, event: Event, progress: JobProgress) -> bytes:
        data: dict[str, Any] = {"job_id": progress.job_id, "seq": event.seq}
        if event.type is EventType.JOB_FAILED:
            data["error"] = event.error
            return _sse(event.type, data, event.seq)

        data |= {
            "total_pages": progress.total_pages,
            "in_order_through": event.in_order_through,
            "highest_finished": event.highest_finished,
        }
        if event.type is EventType.JOB_COMPLETED:
            status = await self._db.run(Store.job_status, progress.job_id)
            assert status
            data |= {
                "done": status.done,
                "degraded": status.degraded,
                "failed": status.failed,
            }
        else:
            data |= {"page_num": event.page_num, "status": event.status}
            if event.error is not None and event.status != "done":
                data["error"] = event.error
            # The stored JSON goes in as it is. It has no line breaks, which
            # would end the event.
            data["result"] = orjson.Fragment(event.result or b"null")
        return _sse(event.type, data, event.seq)


class EventStreamResponse(StreamingResponse):
    media_type = "text/event-stream"

    def __init__(self, events: AsyncGenerator[bytes]) -> None:
        super().__init__(
            events,
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
        self._events = events

    async def __call__(
        self, scope: Scope, receive: Receive, send: Send
    ) -> None:
        """Starlette stops sending when the client disconnects, but leaves the
        generator open.

        Closing it here drops its listener at once instead of at the next
        garbage collection.
        """
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._events.aclose()


def _stream_started(progress: JobProgress) -> bytes:
    """Sent on every connection. It has no SSE id, so it does not change
    `Last-Event-ID`."""
    return _sse(
        EventType.STREAM_STARTED,
        {
            "job_id": progress.job_id,
            "total_pages": progress.total_pages,
            "last_seq": progress.last_seq,
            "in_order_through": progress.in_order_through,
            "highest_finished": progress.highest_finished,
        },
    )


def _sse(
    event_type: EventType, data: dict[str, Any], seq: int | None = None
) -> bytes:
    EVENTS_SENT.labels(event_type).inc()
    event_id = b"" if seq is None else b"id: %d\n" % seq
    return b"%sevent: %s\ndata: %s\n\n" % (
        event_id,
        event_type.encode(),
        orjson.dumps(data),
    )
