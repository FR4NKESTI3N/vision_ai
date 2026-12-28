"""The client against a real HTTP server on localhost."""

import asyncio
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable

import orjson
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer, unused_port
from prometheus_client import REGISTRY

from ocr_pipeline import model_client
from ocr_pipeline.config import LayoutSettings, VlmSettings
from ocr_pipeline.model_client import (
    Answer,
    CallFailed,
    ModelClient,
    PageCall,
    RateLimited,
    parse_retry_after,
    retry_delay,
)
from ocr_pipeline.schemas import LayoutBlock

IMAGE = b"\xff\xd8 not really a jpeg \xff\xd9"
CALL = PageCall(
    job_id="job1",
    page_num=7,
    file_name="बिल / 1.pdf",
    file_page=3,
    trace_id="ab" * 16,
)
BLOCK = {
    "block_id": "b1",
    "layout_tag": "title",
    "bbox": [1, 2, 3.5, 4],
    "reading_order": 1,
}

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


class Model:
    """A model API whose behavior each test sets."""

    def __init__(self) -> None:
        self.handler: Handler = self.default
        self.url = ""
        self.requests: list[web.Request] = []

    async def default(self, request: web.Request) -> web.StreamResponse:
        return web.json_response({"blocks": []})

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.requests.append(request)
        return await self.handler(request)

    def answer(
        self, status: int = 200, body: bytes = b"", **headers: str
    ) -> None:
        async def handler(request: web.Request) -> web.StreamResponse:
            await request.read()
            names = {
                name.replace("_", "-"): value for name, value in headers.items()
            }
            return web.Response(status=status, body=body, headers=names)

        self.handler = handler


@pytest.fixture
async def model() -> AsyncIterator[Model]:
    model = Model()
    app = web.Application()
    app.router.add_post("/{endpoint}", model.handle)
    async with TestServer(app) as server:
        model.url = str(server.make_url("/"))
        yield model


@pytest.fixture
async def client(model: Model) -> AsyncIterator[ModelClient]:
    layout = LayoutSettings(
        url=f"{model.url}layout", timeout_s=0.3, max_in_flight=3
    )
    vlm = VlmSettings(url=f"{model.url}vlm", timeout_s=0.3, max_in_flight=4)
    async with ModelClient(layout, vlm) as client:
        yield client


def calls_counted(model: str, outcome: str) -> float:
    labels = {"model": model, "outcome": outcome}
    return REGISTRY.get_sample_value("ocr_call_seconds_count", labels) or 0


def in_flight(model: str) -> float:
    return (
        REGISTRY.get_sample_value("ocr_calls_in_flight", {"model": model}) or 0
    )


# --- What is sent ---


async def test_layout_request_and_answer(model, client):
    async def handler(request: web.Request) -> web.StreamResponse:
        assert request.content_type == "image/jpeg"
        assert await request.read() == IMAGE
        await asyncio.sleep(0.05)
        return web.json_response({"blocks": [BLOCK]})

    model.handler = handler
    counted = calls_counted("layout", "ok")
    result = await client.layout(CALL, IMAGE)

    assert isinstance(result, Answer)
    assert result.value.blocks == [LayoutBlock.model_validate(BLOCK)]
    assert 0.05 <= result.seconds < 0.3
    assert calls_counted("layout", "ok") == counted + 1

    headers = model.requests[0].headers
    assert model.requests[0].path == "/layout"
    assert headers["X-Job-Id"] == "job1"
    assert headers["X-Page-Num"] == "7"
    assert headers["X-File-Page"] == "3"
    assert headers["X-File-Name"] == "%E0%A4%AC%E0%A4%BF%E0%A4%B2%20%2F%201.pdf"
    assert headers["Idempotency-Key"] == "job1:7:layout"
    assert re.fullmatch(
        rf"00-{'ab' * 16}-[0-9a-f]{{16}}-01", headers["traceparent"]
    )


async def test_vlm_request_and_answer(model, client):
    parts = {}

    async def handler(request: web.Request) -> web.StreamResponse:
        async for part in await request.multipart():
            body = bytes(await part.read())
            parts[part.name] = (
                part.headers["Content-Type"],
                part.filename,
                body,
            )
        return web.json_response(
            {
                "blocks": [{"block_id": "b1", "text": "नमस्ते"}],
                "extra_blocks": [
                    {"after": None, "layout_tag": "table", "text": "|a|"}
                ],
                "key_values": [{"key": "Total", "value": "5"}],
            }
        )

    model.handler = handler
    result = await client.vlm(CALL, IMAGE, [LayoutBlock.model_validate(BLOCK)])

    assert isinstance(result, Answer)
    assert result.value.blocks[0].text == "नमस्ते"
    assert result.value.extra_blocks[0].after is None
    assert result.value.key_values[0].value == "5"

    assert parts.keys() == {"image", "blocks"}
    assert parts["image"] == ("image/jpeg", "page.jpg", IMAGE)
    content_type, file_name, body = parts["blocks"]
    assert content_type.startswith("application/json")
    assert file_name is None  # a form field, not a file upload
    assert orjson.loads(body) == [BLOCK]
    assert model.requests[0].path == "/vlm"
    assert model.requests[0].headers["Idempotency-Key"] == "job1:7:vlm"


async def test_repeated_call_has_the_same_key_and_trace_but_a_new_span(
    model, client
):
    await client.layout(CALL, IMAGE)
    await client.layout(CALL, IMAGE)
    first, second = (request.headers for request in model.requests)
    assert first["Idempotency-Key"] == second["Idempotency-Key"]
    assert first["traceparent"][:35] == second["traceparent"][:35]
    assert first["traceparent"] != second["traceparent"]


# --- What can go wrong ---


@pytest.mark.parametrize(
    ("headers", "expected"),
    [({"Retry_After": "2"}, 2.0), ({}, None)],
    ids=["header", "none"],
)
async def test_429(model, client, headers, expected):
    model.answer(429, **headers)
    assert await client.vlm(CALL, IMAGE, []) == RateLimited(expected)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("0", 0.0),
        ("0.25", 0.25),
        (" 3 ", 3.0),
        ("-1", None),
        ("nan", None),
        ("inf", None),
        ("soon", None),
        ("Wed, 21 Oct 2026 07:28:00 GMT", None),
        ("86400", 60.0),
    ],
)
def test_parse_retry_after(value, expected):
    assert parse_retry_after(value) == expected


@pytest.mark.parametrize(
    ("status", "can_retry"),
    [
        (500, True),
        (503, True),
        (400, False),
        (404, False),
        (307, False),
        (204, False),
    ],
)
async def test_error_status(model, client, status, can_retry):
    model.answer(status, Location="/layout")
    counted = calls_counted("layout", f"http_{status}")
    result = await client.layout(CALL, IMAGE)
    assert result == CallFailed(f"http_{status}", can_retry)
    assert calls_counted("layout", f"http_{status}") == counted + 1
    assert len(model.requests) == 1  # no redirect followed, no hidden retry


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"{",
        b"<html>",
        b"[]",
        b'{"blocks": null}',
        b'{"blocks": [{"block_id": "b1"}]}',
    ],
)
async def test_malformed_answer(model, client, body):
    model.answer(200, body)
    assert await client.layout(CALL, IMAGE) == CallFailed(
        "malformed", can_retry=True
    )


async def test_timeout_without_an_answer(model, client):
    async def hang(request: web.Request) -> web.StreamResponse:
        await asyncio.sleep(5)
        return web.Response()

    model.handler = hang
    start = time.monotonic()
    result = await client.layout(CALL, IMAGE)
    assert result == CallFailed("timeout", can_retry=True)
    assert 0.3 <= time.monotonic() - start < 0.6


async def test_timeout_covers_reading_the_body(model, client):
    async def drip(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        await response.prepare(request)
        for _ in range(100):
            await response.write(b" ")
            await asyncio.sleep(0.05)
        return response

    model.handler = drip
    assert await client.layout(CALL, IMAGE) == CallFailed(
        "timeout", can_retry=True
    )


async def test_connection_refused():
    url = f"http://127.0.0.1:{unused_port()}/"
    async with ModelClient(
        LayoutSettings(url=url), VlmSettings(url=url)
    ) as client:
        assert await client.layout(CALL, IMAGE) == CallFailed(
            "connection", can_retry=True
        )


async def test_connection_lost_in_the_middle_of_the_answer(model, client):
    async def cut(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Length": "1000"})
        await response.prepare(request)
        await response.write(b'{"blocks"')
        request.transport.abort()
        return response

    model.handler = cut
    assert await client.layout(CALL, IMAGE) == CallFailed(
        "connection", can_retry=True
    )


async def test_too_large_an_answer_is_dropped_while_reading(
    model, client, monkeypatch
):
    monkeypatch.setattr(model_client, "MAX_RESPONSE_BYTES", 1000)
    model.answer(200, b'{"blocks": []}' + b" " * 986)
    assert isinstance(await client.layout(CALL, IMAGE), Answer)
    model.answer(200, b'{"blocks": []}' + b" " * 987)
    assert await client.layout(CALL, IMAGE) == CallFailed(
        "too_large", can_retry=True
    )


async def test_the_client_still_works_after_failures(model, client):
    model.answer(500)
    await client.layout(CALL, IMAGE)
    model.answer(200, b'{"blocks": []}')
    assert isinstance(await client.layout(CALL, IMAGE), Answer)


# --- Concurrency ---


async def test_cancellation_gets_through_and_nothing_is_left_in_flight(
    model, client
):
    arrived = asyncio.Event()

    async def hang(request: web.Request) -> web.StreamResponse:
        arrived.set()
        await asyncio.sleep(5)
        return web.Response()

    model.handler = hang
    task = asyncio.create_task(client.vlm(CALL, IMAGE, []))
    await asyncio.wait_for(arrived.wait(), timeout=2)
    assert in_flight("vlm") == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert in_flight("vlm") == 0


async def test_all_slots_of_both_models_can_be_in_flight_together(
    model, client
):
    everyone = asyncio.Barrier(3 + 4)

    async def wait_for_everyone(request: web.Request) -> web.StreamResponse:
        await everyone.wait()  # passes only if all 7 calls reach the server
        return web.json_response({"blocks": []})

    model.handler = wait_for_everyone
    results = await asyncio.gather(
        *(client.layout(CALL, IMAGE) for _ in range(3)),
        *(client.vlm(CALL, IMAGE, []) for _ in range(4)),
    )
    assert all(isinstance(result, Answer) for result in results)


# --- Retry delay ---


def test_retry_delay_doubles_up_to_the_cap():
    def longest(attempt: int) -> float:
        delays = [retry_delay(attempt, 1.0, 10.0) for _ in range(5000)]
        assert min(delays) >= 0
        assert min(delays) < 0.05 * max(delays)
        return max(delays)

    for attempt, limit in [(1, 1), (2, 2), (3, 4), (4, 8), (5, 10), (50, 10)]:
        assert 0.95 * limit < longest(attempt) <= limit
