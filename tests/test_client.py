"""Tests of the client against a scripted server that misbehaves on purpose."""

import json
import time
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from aiohttp import web

from ocr_pipeline import client as client_module
from ocr_pipeline.client import (
    ApiError,
    PageAssembler,
    PipelineClient,
    StreamEvent,
)

STARTED = b'event: stream_started\ndata: {"total_pages":3}\n\n'
KEEPALIVE = b": keepalive\n\n"


def page(seq: int, text: str = "") -> bytes:
    data = json.dumps({"seq": seq, "page_num": seq, "text": text})
    return f"id: {seq}\nevent: page_completed\ndata: {data}\n\n".encode()


def completed(seq: int) -> bytes:
    return (
        f'id: {seq}\nevent: job_completed\ndata: {{"seq":{seq}}}\n\n'.encode()
    )


class Script:
    """Answers each request with the next step: an HTTP status, or pieces of a
    stream.

    After the pieces the connection breaks, unless the script says that the
    stream ends cleanly.
    """

    def __init__(self) -> None:
        self.steps: list[int | list[bytes]] = []
        self.clean_end = False
        self.asked_after: list[str] = []
        self.uploads: list[list[tuple[str | None, bytes]]] = []

    async def events(self, request: web.Request) -> web.StreamResponse:
        self.asked_after.append(request.headers["Last-Event-ID"])
        step = self.steps.pop(0) if len(self.steps) > 1 else self.steps[0]
        if isinstance(step, int):
            return web.Response(status=step, text="scripted")
        response = web.StreamResponse()
        await response.prepare(request)
        for piece in step:
            await response.write(piece)
        if not self.clean_end:
            assert request.transport
            request.transport.close()
        return response

    async def upload(self, request: web.Request) -> web.Response:
        parts = [
            (part.filename, bytes(await part.read()))
            async for part in await request.multipart()
        ]
        self.uploads.append(parts)
        if len(self.uploads) < 3:
            return web.Response(
                status=429, headers={"Retry-After": "0"}, text="full"
            )
        return web.json_response({"job_id": "job"}, status=202)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    monkeypatch.setattr(client_module, "RECONNECT_DELAY_S", 0.001)
    return Script()


@pytest.fixture
async def client(script: Script) -> AsyncIterator[PipelineClient]:
    app = web.Application(client_max_size=10_000_000)
    app.router.add_get("/v1/jobs/job/events", script.events)
    app.router.add_post("/v1/jobs", script.upload)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    host, port = runner.addresses[0][:2]
    async with PipelineClient(f"http://{host}:{port}/") as client:
        yield client
    await runner.cleanup()


async def read(client: PipelineClient, last_seq: int = 0) -> list[StreamEvent]:
    return [event async for event in client.events("job", last_seq)]


async def test_events_in_pieces_of_any_size(
    client: PipelineClient, script: Script
) -> None:
    long_text = "x" * 500_000  # aiohttp cannot read a line of this length
    stream = STARTED + KEEPALIVE + page(1) + page(2, long_text) + completed(3)
    script.steps = [[bytes([byte]) for byte in stream[:200]] + [stream[200:]]]
    before = time.monotonic()
    events = await read(client)
    assert [(event.type.value, event.seq) for event in events] == [
        ("stream_started", None),
        ("page_completed", 1),
        ("page_completed", 2),
        ("job_completed", 3),
    ]
    assert events[2].data["text"] == long_text
    assert (
        before
        < events[0].received_at
        <= events[-1].received_at
        < time.monotonic()
    )


@pytest.mark.parametrize("clean_end", [False, True])
async def test_reconnects_after_the_last_complete_event(
    client: PipelineClient, script: Script, clean_end: bool
) -> None:
    script.clean_end = clean_end
    script.steps = [
        [STARTED + page(1), page(2)[:-10]],  # breaks inside an event
        503,
        [STARTED],
        # Page 1 again, which must be ignored.
        [STARTED + page(1) + page(2) + completed(3)],
    ]
    assert [event.seq for event in await read(client)] == [None, 1, 2, 3]
    assert script.asked_after == ["0", "1", "1", "1"]


async def test_starts_where_the_caller_asks(
    client: PipelineClient, script: Script
) -> None:
    script.steps = [[STARTED + completed(8)]]
    assert [event.seq for event in await read(client, last_seq=7)] == [None, 8]
    script.steps = [204]
    assert await read(client, last_seq=8) == []
    assert script.asked_after == ["7", "8"]


async def test_gives_up_only_after_failures_in_a_row(
    client: PipelineClient, script: Script, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(client_module, "MAX_FAILURES", 3)
    script.steps = [500, 500, [page(1)], 500, 500]
    with pytest.raises(ConnectionError):
        await read(client)
    # The dropped connection that brought page 1 is the first failure of the
    # second row.
    assert len(script.asked_after) == 5


async def test_an_unknown_job_is_not_tried_again(
    client: PipelineClient, script: Script
) -> None:
    script.steps = [404]
    with pytest.raises(ApiError, match="404") as error:
        await read(client)
    assert error.value.status == 404
    assert len(script.asked_after) == 1


async def test_submit(
    client: PipelineClient, script: Script, tmp_path: Path
) -> None:
    files = [tmp_path / "पृष्ठ 1.png", tmp_path / "b.png"]
    for path in files:
        path.write_bytes(path.name.encode() * 50_000)
    with pytest.raises(ApiError, match="429"):
        await client.submit(files)
    assert await client.submit(files, wait_if_full=True) == "job"
    assert (
        script.uploads
        == [[(path.name, path.read_bytes()) for path in files]] * 3
    )


@pytest.mark.parametrize(
    ("arrivals", "shown"),
    [
        ([1, 2, 3], [[1], [2], [3]]),
        ([2, 1, 3], [[], [1, 2], [3]]),
        ([4, 3, 2, 1], [[], [], [], [1, 2, 3, 4]]),
    ],
)
def test_assembler(arrivals: list[int], shown: list[list[int]]) -> None:
    statuses = {1: "failed", 2: "degraded", 3: "done", 4: "done"}
    assembler = PageAssembler()
    for number, expected in zip(arrivals, shown, strict=True):
        pages = assembler.add({"page_num": number, "status": statuses[number]})
        assert [page["page_num"] for page in pages] == expected
        assert [page["status"] for page in pages] == [
            statuses[n] for n in expected
        ]
