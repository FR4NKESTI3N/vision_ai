"""JSON logs, trace context and memory tracking, used by every service."""

import asyncio
import contextlib
import logging
import re
import secrets
import sys
import time
from collections.abc import Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

import orjson
import psutil
from prometheus_client import Gauge

# Never changed in place: each log_context() sets a new dict, so async tasks
# cannot mix fields.
_context: ContextVar[dict[str, Any] | None] = ContextVar(
    "log_context", default=None
)

_TRACEPARENT = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}$")

_rss = Gauge(
    "ocr_rss_bytes",
    "Memory of the service with its child processes",
    ["service"],
)
_rss_peak = Gauge(
    "ocr_rss_peak_bytes", "Highest ocr_rss_bytes since start", ["service"]
)


@contextlib.contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Add fields (trace_id, job_id, page, stage, attempt) to every log line
    inside the block.

    Tasks created inside the block inherit the fields.
    """
    token = _context.set({**(_context.get() or {}), **fields})
    try:
        yield
    finally:
        _context.reset(token)


def new_trace_id() -> str:
    return secrets.token_hex(16)


def trace_id_from_header(traceparent: str | None) -> str:
    """The trace ID from a W3C `traceparent` header, or a new one if it is
    missing or invalid."""
    match = _TRACEPARENT.match(traceparent or "")
    if match and match[1] != "0" * 32 and match[2] != "0" * 16:
        return match[1]
    return new_trace_id()


def traceparent(trace_id: str) -> str:
    """A `traceparent` header for one outgoing call, with a new span ID."""
    return f"00-{trace_id}-{secrets.token_hex(8)}-01"


class JsonFormatter(logging.Formatter):
    """One JSON object per line. Fields passed with `extra={...}` are
    included."""

    # Fields of every log record, plus one that uvicorn adds for coloured
    # terminals.
    _STANDARD = frozenset(vars(logging.makeLogRecord({}))) | {
        "message",
        "asctime",
        "taskName",
        "color_message",
    }

    def __init__(self, service: str) -> None:
        super().__init__()
        self._service = service

    def format(self, record: logging.LogRecord) -> str:
        line: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "service": self._service,
            "logger": record.name,
            "message": record.getMessage(),
            **(_context.get() or {}),
        }
        line.update(
            (k, v) for k, v in vars(record).items() if k not in self._STANDARD
        )
        if record.exc_info:
            line["exception"] = self.formatException(record.exc_info)
        return orjson.dumps(line, default=str).decode()


def configure_logging(service: str, level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    logging.basicConfig(level=level, handlers=[handler], force=True)
    # One line per HTTP request adds nothing to our own logs.
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)


def process_tree_rss() -> int:
    """Memory of this process and its children in bytes. Shared pages count once
    per process."""
    me = psutil.Process()
    total = 0
    for process in [me, *me.children(recursive=True)]:
        # A child may exit while we look.
        with contextlib.suppress(psutil.Error):
            total += process.memory_info().rss
    return total


async def track_memory(service: str, interval_s: float = 0.2) -> None:
    """Keep the memory metrics up to date. Run as a background task."""
    peak = 0
    while True:
        rss = await asyncio.to_thread(process_tree_rss)
        peak = max(peak, rss)
        _rss.labels(service).set(rss)
        _rss_peak.labels(service).set(peak)
        await asyncio.sleep(interval_s)


class Stopwatch:
    """Elapsed seconds since creation."""

    def __init__(self) -> None:
        self._start = time.monotonic()

    @property
    def seconds(self) -> float:
        return time.monotonic() - self._start
