import asyncio
import json
import logging

import pytest

from ocr_pipeline.telemetry import (
    JsonFormatter,
    log_context,
    process_tree_rss,
    trace_id_from_header,
    traceparent,
)

TRACE = "4bf92f3577b34da6a3ce929d0e0e4736"


def log_line(message: str = "hello", **extra: object) -> dict:
    record = logging.makeLogRecord(
        {"name": "test", "msg": message, "levelname": "INFO", **extra}
    )
    return json.loads(JsonFormatter("worker").format(record))


def test_log_line_has_context_and_extra_fields() -> None:
    with log_context(trace_id=TRACE, job_id="j1"), log_context(page=3):
        line = log_line(duration_s=1.5)
    assert line["message"] == "hello"
    assert line["service"] == "worker"
    assert (line["trace_id"], line["job_id"], line["page"]) == (TRACE, "j1", 3)
    assert line["duration_s"] == 1.5
    assert "job_id" not in log_line()


def test_exception_stays_on_one_line() -> None:
    try:
        raise ValueError("boom")
    except ValueError as error:
        record = logging.makeLogRecord(
            {
                "msg": "failed",
                "exc_info": (type(error), error, error.__traceback__),
            }
        )
    text = JsonFormatter("api").format(record)
    assert "\n" not in text
    assert "ValueError: boom" in json.loads(text)["exception"]


async def test_context_does_not_leak_between_tasks() -> None:
    async def task(page: int) -> list[int]:
        seen = []
        with log_context(page=page):
            for _ in range(3):
                await asyncio.sleep(0)
                seen.append(log_line()["page"])
        return seen

    with log_context(trace_id=TRACE):
        results = await asyncio.gather(*(task(page) for page in range(20)))
    assert results == [[page] * 3 for page in range(20)]


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "nonsense",
        f"00-{TRACE}-short-01",
        "00-" + "0" * 32 + "-00f067aa0ba902b7-01",
    ],
)
def test_bad_traceparent_gives_a_new_trace(header: str | None) -> None:
    trace_id = trace_id_from_header(header)
    assert len(trace_id) == 32
    assert trace_id not in (TRACE, "0" * 32)


def test_traceparent_round_trip() -> None:
    first, second = traceparent(TRACE), traceparent(TRACE)
    assert trace_id_from_header(first) == TRACE
    assert first != second  # a new span for each call


def test_process_tree_rss_is_plausible() -> None:
    assert 5_000_000 < process_tree_rss() < 5_000_000_000
