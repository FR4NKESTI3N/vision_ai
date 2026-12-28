"""Tests of the api over real sockets. There is no worker: the tests write to
the store like one."""

import asyncio
import contextlib
import gc
import io
import json
import logging
import os
import socket
import statistics
import sys
import time
import tracemalloc
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import psutil
import pytest
from prometheus_client import REGISTRY

from ocr_pipeline.api import streams, uploads
from ocr_pipeline.api.evaluation import EvaluationProcess
from ocr_pipeline.api.server import (
    RECEIVE_BUFFER_BYTES,
    Server,
    create_server,
    listen,
)
from ocr_pipeline.api.streams import EventStreamResponse, Listener
from ocr_pipeline.client import PageAssembler, PipelineClient
from ocr_pipeline.config import LimitSettings, Settings
from ocr_pipeline.schemas import JobState, Stage
from ocr_pipeline.store import (
    Database,
    JobProgress,
    NewJob,
    PageSource,
    Store,
    StoredFile,
)
from ocr_pipeline.telemetry import JsonFormatter

PDF = b"%PDF-1.7 test"
EMPTY = {"pages": []}


@dataclass
class Api:
    port: int
    server: Server
    settings: Settings
    db: Database  # the worker's own connection
    http: aiohttp.ClientSession
    client: PipelineClient

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def folders(self) -> list[str]:
        return sorted(path.name for path in self.settings.uploads_dir.iterdir())

    async def post(self, form, **options) -> tuple[int, dict]:
        async with self.http.post(
            f"{self.url}/v1/jobs", data=form, **options
        ) as response:
            return response.status, await response.json()

    async def stream(self, job_id: str, **headers) -> aiohttp.ClientResponse:
        return await self.http.get(
            f"{self.url}/v1/jobs/{job_id}/events", headers=headers
        )

    async def new_job(
        self, job_id: str = "job", pages: int | None = None
    ) -> str:
        await self.db.run(
            Store.create_job,
            NewJob(job_id, "trace", [StoredFile("a", "/a")]),
            1.0,
        )
        if pages:
            await self.count_pages(job_id, pages)
        return job_id

    async def count_pages(self, job_id: str, pages: int) -> None:
        sources = [PageSource(0, page) for page in range(1, pages + 1)]
        await self.db.run(Store.save_page_count, job_id, sources, 1.0)

    async def finish(
        self, job_id: str, page: int, status="done", error=None, text=""
    ) -> None:
        result = json.dumps({"page_num": page, "text": text}).encode()
        finished = await self.db.run(
            Store.finish_page, job_id, page, Stage.LAYOUT, status, result, error
        )
        assert finished.applied


@contextlib.asynccontextmanager
async def running_api(data_dir: Path, **options) -> AsyncIterator[Api]:
    limits = LimitSettings(**options.pop("limits", {}))
    settings = Settings(data_dir=data_dir, limits=limits, **options)
    server = create_server(settings)
    with socket.create_server(("127.0.0.1", 0)) as listening:
        port = listening.getsockname()[1]
        serving = asyncio.create_task(server.serve(sockets=[listening]))
        while not server.started:
            assert not serving.done(), serving
            await asyncio.sleep(0.01)
        db = await Database.open(settings.db_path)
        try:
            async with (
                aiohttp.ClientSession() as http,
                PipelineClient(f"http://127.0.0.1:{port}") as client,
            ):
                yield Api(port, server, settings, db, http, client)
        finally:
            server.should_exit = True
            await serving
            await db.close()


@pytest.fixture
async def api(tmp_path: Path) -> AsyncIterator[Api]:
    async with running_api(tmp_path) as running:
        yield running


def saved_files(job: NewJob) -> list[tuple[str, bytes]]:
    return [(file.name, Path(file.path).read_bytes()) for file in job.files]


def form(*files: tuple[str, bytes], field: str = "files") -> aiohttp.FormData:
    data = aiohttp.FormData(quote_fields=False)
    for name, content in files:
        data.add_field(field, content, filename=name)
    return data


async def eventually(condition, timeout_s: float = 5) -> None:
    async with asyncio.timeout(timeout_s):
        # The conditions are outside of our control, so we have to poll.
        while not condition():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


def metric(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def open_streams() -> float:
    return metric("ocr_open_streams")


# --- Uploads ---


async def test_upload_creates_a_job_the_worker_can_read(api: Api) -> None:
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    status, body = await api.post(
        form(("चालान.pdf", PDF)),
        headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"},
    )
    job_id = body["job_id"]

    assert status == 202
    assert body["status_url"] == f"/v1/jobs/{job_id}"
    assert body["events_url"] == f"/v1/jobs/{job_id}/events"
    [job] = await api.db.run(Store.uncounted_jobs, 10)
    assert (job.job_id, job.trace_id) == (job_id, trace_id)
    assert saved_files(job) == [("चालान.pdf", PDF)]
    assert api.folders() == [job_id]


async def test_images_keep_their_order_and_their_bytes(api: Api) -> None:
    images = [(f"{n}.png", os.urandom(300_000 + n)) for n in range(5)]
    await api.post(form(*images))
    [job] = await api.db.run(Store.uncounted_jobs, 10)
    assert saved_files(job) == images


async def test_the_clients_file_name_is_never_a_path(api: Api) -> None:
    _, body = await api.post(form(("../../evil.pdf", PDF)))
    _, long_name = await api.post(form(("x" * 1000, PDF)))
    evil, long = await api.db.run(Store.uncounted_jobs, 10)
    assert (
        Path(evil.files[0].path)
        == api.settings.uploads_dir / body["job_id"] / "file-0"
    )
    assert evil.files[0].name == "../../evil.pdf"
    assert Path(long.files[0].path).parent.name == long_name["job_id"]
    assert long.files[0].name == "x" * 255


def _raw_form(*parts: bytes, end: bytes = b"--B--\r\n") -> dict:
    return {
        "data": b"".join(b"--B\r\n" + part + b"\r\n" for part in parts) + end,
        "headers": {"Content-Type": "multipart/form-data; boundary=B"},
    }


FILE_PART = (
    b'Content-Disposition: form-data; name="files"; filename="a.pdf"\r\n\r\n'
    + PDF
)


@pytest.mark.parametrize(
    ("request_options", "message"),
    [
        (
            {"data": b"{}", "headers": {"Content-Type": "application/json"}},
            "Send multipart",
        ),
        (
            {"data": b"", "headers": {"Content-Type": "multipart/form-data"}},
            "Send multipart",
        ),
        (_raw_form(), "no file"),
        (_raw_form(FILE_PART, end=b""), "incomplete"),
        (_raw_form(end=b"nonsense"), "incomplete"),
        (
            _raw_form(b"Content-Disposition: form-data\r\n\r\nx"),
            "Unexpected field ''",
        ),
        (_raw_form(b"X: " + b"x" * 10_000 + b"\r\n\r\nx"), "invalid"),
        (
            _raw_form(
                b'Content-Disposition: form-data; name="files"\r\n\r\ntext'
            ),
            "must be a file",
        ),
        (
            {"data": form(("a.pdf", PDF), field="document")},
            "Unexpected field 'document'",
        ),
        ({"data": form(("a.pdf", b""))}, "'a.pdf' is empty"),
        (
            {"data": form(("a.png", b"png"), ("b.pdf", PDF))},
            "one PDF or several images",
        ),
        (
            {"data": form(*[(f"{n}.png", b"png") for n in range(4)])},
            "at most 3 files",
        ),
    ],
)
async def test_invalid_uploads_are_refused_and_leave_nothing(
    tmp_path: Path, request_options: dict, message: str
) -> None:
    async with running_api(tmp_path, limits={"max_pages_per_job": 3}) as api:
        async with api.http.post(
            f"{api.url}/v1/jobs", **request_options
        ) as response:
            assert response.status == 422
            assert message in (await response.json())["detail"]
        assert api.folders() == []
        assert await api.db.run(Store.unfinished_jobs) == 0


async def test_too_large_is_noticed_while_the_upload_arrives(
    tmp_path: Path,
) -> None:
    async with running_api(
        tmp_path, limits={"max_upload_bytes": 1_000_000}
    ) as api:
        sent = 0

        async def endless() -> AsyncIterator[bytes]:  # no Content-Length
            nonlocal sent
            yield b"--B\r\n" + FILE_PART
            while True:
                sent += 50_000
                yield b"x" * 50_000

        headers = {"Content-Type": "multipart/form-data; boundary=B"}
        async with asyncio.timeout(10):
            async with api.http.post(
                f"{api.url}/v1/jobs", data=endless(), headers=headers
            ) as response:
                assert response.status == 413
        assert sent >= 1_000_000
        assert api.folders() == []


async def _send_headers(api: Api, path: str, *headers: str) -> tuple:
    reader, writer = await asyncio.open_connection("127.0.0.1", api.port)
    lines = [f"POST {path} HTTP/1.1", "Host: x", *headers, "", ""]
    writer.write("\r\n".join(lines).encode())
    return reader, writer


async def test_too_large_is_refused_from_the_content_length_alone(
    tmp_path: Path,
) -> None:
    async with running_api(tmp_path, limits={"max_upload_bytes": 1000}) as api:
        reader, writer = await _send_headers(
            api,
            "/v1/jobs",
            "Content-Type: multipart/form-data; boundary=B",
            "Content-Length: 1001",
            "Expect: 100-continue",
        )
        async with asyncio.timeout(5):
            assert b" 413 " in await reader.readline()  # and not "100 Continue"
        writer.close()
        assert api.folders() == []


UPLOAD_HEADERS = (
    "Content-Type: multipart/form-data; boundary=B",
    "Content-Length: 1000",
    "Expect: 100-continue",
)


async def test_a_full_queue_is_refused_before_the_body(tmp_path: Path) -> None:
    async with running_api(tmp_path, limits={"max_unfinished_jobs": 1}) as api:
        await api.new_job("one")
        reader, writer = await _send_headers(api, "/v1/jobs", *UPLOAD_HEADERS)
        async with asyncio.timeout(5):
            answer = await reader.readuntil(b"\r\n\r\n")
        assert b" 429 " in answer  # and not "100 Continue"
        assert b"\r\nretry-after: 30\r\n" in answer
        writer.close()
        assert (await api.post(form(("a.pdf", PDF))))[0] == 429
        assert api.folders() == []
        assert await api.db.run(Store.unfinished_jobs) == 1


async def test_uploads_at_once_go_over_the_limit_by_less_than_those_being_read(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(uploads, "MAX_READ_AT_ONCE", 3)
    async with running_api(tmp_path, limits={"max_unfinished_jobs": 2}) as api:
        await api.new_job("one")  # one place left
        body = b"--B\r\n" + FILE_PART + b"\r\n--B--\r\n"
        headers = (
            *UPLOAD_HEADERS[:1],
            f"Content-Length: {len(body)}",
            *UPLOAD_HEADERS[2:],
        )
        reading = [
            await _send_headers(api, "/v1/jobs", *headers) for _ in range(3)
        ]
        async with asyncio.timeout(5):
            # All three passed the check before any of them is saved.
            for reader, _ in reading:
                assert b" 100 " in await reader.readline()
            waiting = [
                asyncio.create_task(api.post(form(("a.pdf", PDF))))
                for _ in range(7)
            ]
            for reader, writer in reading:
                writer.write(body)
                await reader.readline()
                assert b" 202 " in await reader.readline()
                writer.close()
            assert [status for status, _ in await asyncio.gather(*waiting)] == [
                429
            ] * 7
        assert await api.db.run(Store.unfinished_jobs) == 1 + 3
        assert len(api.folders()) == 3


async def test_an_aborted_upload_leaves_nothing(api: Api) -> None:
    _, writer = await _send_headers(api, "/v1/jobs", *UPLOAD_HEADERS)
    writer.write(b"--B\r\n" + FILE_PART)
    await eventually(
        lambda: any(api.settings.uploads_dir.glob("*.part/file-0"))
    )
    writer.close()
    await eventually(lambda: api.folders() == [])
    assert await api.db.run(Store.unfinished_jobs) == 0


async def test_an_upload_that_goes_silent_is_ended(
    api: Api, monkeypatch
) -> None:
    monkeypatch.setattr(uploads, "MAX_SILENCE_S", 0.2)
    reader, writer = await _send_headers(
        api,
        "/v1/jobs",
        "Content-Type: multipart/form-data; boundary=B",
        "Content-Length: 1000",
    )
    writer.write(b"--B\r\n" + FILE_PART)
    async with asyncio.timeout(5):
        assert b" 408 " in await reader.readline()
    writer.close()
    assert api.folders() == []


async def test_files_are_deleted_when_the_job_cannot_be_saved(
    api: Api, monkeypatch
) -> None:
    def fail(*_, **__) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(Store, "create_job", fail)
    async with api.http.post(
        f"{api.url}/v1/jobs", data=form(("a.pdf", PDF))
    ) as response:
        assert response.status == 500
    assert api.folders() == []


async def test_start_deletes_uploads_without_a_job(tmp_path: Path) -> None:
    async with running_api(tmp_path) as api:
        await api.new_job("known")
        for name in ("known", "unknown", "half.part", "known.part"):
            (api.settings.uploads_dir / name).mkdir()
            (api.settings.uploads_dir / name / "file-0").write_bytes(PDF)
    async with running_api(tmp_path) as api:
        assert api.folders() == ["known"]


# --- Streams ---


async def test_stream_format(api: Api) -> None:
    job = await api.new_job(pages=2)
    await api.finish(job, 2)
    await api.finish(job, 1, status="degraded", error="VLM timeout")
    response = await api.stream(job)
    assert response.headers["Content-Type"].startswith("text/event-stream")
    window = '"in_order_through":%d,"highest_finished":2'
    assert (await response.text()).split("\n\n") == [
        "event: stream_started\n"
        'data: {"job_id":"job","total_pages":2,"last_seq":3,'
        + (window % 2)
        + "}",
        "id: 1\nevent: page_completed\n"
        'data: {"job_id":"job","seq":1,"total_pages":2,'
        + (window % 0)
        + ',"page_num":2,"status":"done","result":{"page_num": 2, "text": ""}}',
        "id: 2\nevent: page_completed\n"
        'data: {"job_id":"job","seq":2,"total_pages":2,'
        + (window % 2)
        + ',"page_num":1,"status":"degraded","error":"VLM timeout",'
        '"result":{"page_num": 1, "text": ""}}',
        "id: 3\nevent: job_completed\n"
        'data: {"job_id":"job","seq":3,"total_pages":2,'
        + (window % 2)
        + ',"done":1,"degraded":1,"failed":0}',
        "",
    ]


async def test_live_stream_to_two_clients(api: Api) -> None:
    job = await api.new_job()

    async def read() -> tuple[list, list]:
        assembler, seen, shown = PageAssembler(), [], []
        async for event in api.client.events(job):
            seen.append((event.type.value, event.seq))
            if event.type == "page_completed":
                shown += [
                    page["page_num"] for page in assembler.add(event.data)
                ]
        return seen, shown

    clients = [asyncio.create_task(read()) for _ in range(2)]
    await eventually(lambda: open_streams() == 2)
    await api.count_pages(job, 30)
    for page in reversed(range(1, 31)):
        await api.finish(job, page)
        await asyncio.sleep(0.003 * (page % 5))
    expected = [("stream_started", None)]
    expected += [("page_completed", seq) for seq in range(1, 31)]
    expected += [("job_completed", 31)]
    async with asyncio.timeout(5):
        assert (
            await asyncio.gather(*clients)
            == [(expected, list(range(1, 31)))] * 2
        )
    await eventually(lambda: open_streams() == 0)


async def test_failed_job_has_only_job_failed(api: Api) -> None:
    job = await api.new_job()
    response = await api.stream(job)
    await api.db.run(Store.fail_job, job, "The PDF is damaged.")
    assert await response.text() == (
        "id: 1\nevent: job_failed\n"
        'data: {"job_id":"job","seq":1,"error":"The PDF is damaged."}\n\n'
    )
    assert (await api.stream(job, **{"Last-Event-ID": "1"})).status == 204


async def test_reconnect_continues_after_the_last_event(api: Api) -> None:
    job = await api.new_job(pages=3)
    await api.finish(job, 1)
    await api.finish(job, 2)
    response = await api.stream(job, **{"Last-Event-ID": "1"})
    await api.finish(job, 3)
    lines = (await response.text()).splitlines()
    assert lines[0] == "event: stream_started"
    assert [line for line in lines if line.startswith("id: ")] == [
        "id: 2",
        "id: 3",
        "id: 4",
    ]
    assert (await api.stream(job, **{"Last-Event-ID": "3"})).status == 200
    nothing_left = await api.stream(job, **{"Last-Event-ID": "4"})
    assert (nothing_left.status, await nothing_left.read()) == (204, b"")


async def test_stream_errors(api: Api) -> None:
    job = await api.new_job()
    assert (await api.stream("unknown")).status == 404
    for invalid in ("abc", "-1", "9" * 30):
        assert (
            await api.stream(job, **{"Last-Event-ID": invalid})
        ).status == 422


async def test_a_last_event_id_that_does_not_exist_yet_still_ends(
    api: Api,
) -> None:
    job = await api.new_job(pages=1)
    response = await api.stream(job, **{"Last-Event-ID": "50"})
    await eventually(lambda: open_streams() == 1)
    await api.finish(job, 1)
    async with asyncio.timeout(5):
        text = await response.text()
    assert "event: stream_started" in text
    assert "id: " not in text


async def test_keepalive_also_before_the_pages_are_counted(
    tmp_path: Path,
) -> None:
    async with running_api(tmp_path, keepalive_s=0.05) as api:
        response = await api.stream(await api.new_job())
        async with asyncio.timeout(5):
            assert (
                await response.content.readexactly(28)
                == b": keepalive\n\n" * 2 + b": "
            )
        response.close()


async def test_fifty_streams_share_one_query(api: Api, monkeypatch) -> None:
    asked: list[int] = []
    progress = Store.progress

    def counted(self: Store, job_ids) -> dict[str, JobProgress]:
        asked.append(len(job_ids))
        return progress(self, job_ids)

    monkeypatch.setattr(Store, "progress", counted)
    await asyncio.sleep(0.1)
    assert asked == []  # nobody listens, so nobody asks

    jobs = [await api.new_job(f"job-{n}", pages=20) for n in range(50)]

    async def read(job: str) -> list[int | None]:
        return [event.seq async for event in api.client.events(job)]

    readers = [asyncio.create_task(read(job)) for job in jobs]
    await eventually(lambda: open_streams() == 50)
    start, polls = time.monotonic(), len(asked)
    await asyncio.sleep(0.5)
    assert len(asked) - polls <= (time.monotonic() - start) / 0.020 + 1
    assert asked[-1] == 50

    for page in range(1, 21):
        await asyncio.gather(*(api.finish(job, page) for job in jobs))
    async with asyncio.timeout(10):
        assert await asyncio.gather(*readers) == [[None, *range(1, 22)]] * 50

    await eventually(lambda: open_streams() == 0)
    await asyncio.sleep(0.05)
    polls = len(asked)
    await asyncio.sleep(0.1)
    assert len(asked) == polls


async def test_a_client_that_stops_reading_costs_one_batch(
    api: Api, monkeypatch
) -> None:
    rows_read = 0
    events_after = Store.events_after

    def counted(self: Store, *args, **kwargs) -> list:
        nonlocal rows_read
        rows = events_after(self, *args, **kwargs)
        rows_read += len(rows)
        return rows

    monkeypatch.setattr(Store, "events_after", counted)
    pages, text = 100, "x" * 200_000
    job = await api.new_job(pages=pages)
    for page in range(1, pages + 1):
        await api.finish(job, page, text=text)
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", api.port, limit=1024
    )
    writer.get_extra_info("socket").setsockopt(
        socket.SOL_SOCKET, socket.SO_RCVBUF, 4096
    )
    writer.write(
        f"GET /v1/jobs/{job}/events HTTP/1.1\r\nHost: x\r\n\r\n".encode()
    )
    await reader.readline()

    await asyncio.sleep(0.2)
    assert 0 < rows_read <= 30  # what fits in the socket buffers, and one batch

    # The other client gets everything while this one is stuck.
    async with asyncio.timeout(20):
        fast = [event.seq async for event in api.client.events(job)]
    assert fast == [None, *range(1, pages + 2)]

    # When it reads again, nothing is missing.
    received = b""
    async with asyncio.timeout(20):
        while b"event: job_completed" not in received[-1000:]:
            received += await reader.read(1_000_000)
    ids = [
        int(line[4:])
        for line in received.split(b"\n")
        if line.startswith(b"id: ")
    ]
    assert ids == list(range(1, pages + 2))
    writer.close()


async def test_uploads_over_the_limit_wait_for_their_turn(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(uploads, "MAX_READ_AT_ONCE", 1)
    async with running_api(tmp_path) as api:
        headers = (
            "Content-Type: multipart/form-data; boundary=B",
            "Content-Length: 1000",
            "Expect: 100-continue",
        )
        first_reader, first = await _send_headers(api, "/v1/jobs", *headers)
        assert b" 100 " in await first_reader.readline()
        second_reader, second = await _send_headers(api, "/v1/jobs", *headers)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.2):
                await second_reader.readline()
        first.close()
        async with asyncio.timeout(5):
            assert b" 100 " in await second_reader.readline()
        second.close()


async def test_a_disconnect_drops_the_listener(api: Api, caplog) -> None:
    waiting = await api.stream(await api.new_job("waiting"))
    stuck_job = await api.new_job("stuck", pages=20)
    for page in range(1, 21):
        await api.finish(stuck_job, page, text="x" * 1_000_000)
    stuck = await api.stream(stuck_job)
    await eventually(lambda: open_streams() == 2)
    await asyncio.sleep(0.2)
    assert open_streams() == 2  # `stuck` is blocked while sending
    waiting.close()
    await eventually(lambda: open_streams() == 1)
    stuck.close()
    await eventually(lambda: open_streams() == 0)
    await asyncio.sleep(0.05)
    assert [
        record for record in caplog.records if record.levelname == "ERROR"
    ] == []


async def test_a_disconnect_closes_the_event_generator() -> None:
    closed = False

    async def events() -> AsyncGenerator[bytes]:
        nonlocal closed
        try:
            yield b"event"
        finally:
            closed = True

    async def receive() -> dict:
        await asyncio.sleep(0.01)
        return {"type": "http.disconnect"}

    async def send(message) -> None:
        if message["type"] == "http.response.body":
            await asyncio.Event().wait()  # a client that does not read

    # This reference keeps the garbage collector from closing it.
    generator = events()
    await EventStreamResponse(generator)({"type": "http"}, receive, send)
    assert closed


async def test_streams_survive_a_database_error(api: Api, monkeypatch) -> None:
    monkeypatch.setattr(streams, "PAUSE_AFTER_ERROR_S", 0.05)
    failed = asyncio.Event()
    progress = Store.progress

    def fail(self: Store, job_ids) -> dict[str, JobProgress]:
        failed.set()
        raise OSError("disk error")

    monkeypatch.setattr(Store, "progress", fail)
    job = await api.new_job()
    response = await api.stream(job)
    await failed.wait()
    monkeypatch.setattr(Store, "progress", progress)
    await api.count_pages(job, 1)
    await api.finish(job, 1)
    async with asyncio.timeout(5):
        assert "job_completed" in await response.text()


async def test_a_change_between_two_waits_is_not_lost() -> None:
    def progress(last_seq: int) -> JobProgress:
        return JobProgress("job", JobState.PROCESSING, 9, last_seq, 0, 0)

    listener = Listener(progress(0))
    listener.update(progress(0))
    assert not await listener.wait(0.01)
    listener.update(progress(1))  # nobody waits at this moment
    assert await listener.wait(0.01)
    assert listener.progress.last_seq == 1
    assert not await listener.wait(0.01)


async def test_first_event_comes_within_200_ms(api: Api) -> None:
    """From the saved job to `stream_started`, with a worker that looks for jobs
    every 20 ms."""

    async def worker() -> None:
        while True:
            for job in await api.db.run(Store.uncounted_jobs, 10):
                await api.count_pages(job.job_id, 1)
            await asyncio.sleep(0.020)

    async def first_event(n: int) -> float:
        start = time.monotonic()
        job = await api.new_job(f"job-{n}")
        async for event in api.client.events(job):
            assert event.type == "stream_started"
            return event.received_at - start
        raise AssertionError

    task = asyncio.create_task(worker())
    one_by_one = [await first_event(n) for n in range(20)]
    at_once = await asyncio.gather(*(first_event(n) for n in range(100, 150)))
    task.cancel()
    for name, times in (("one by one", one_by_one), ("50 at once", at_once)):
        print(
            f"{name}: median {statistics.median(times):.3f} s, max "
            f"{max(times):.3f} s"
        )
        assert max(times) < 0.2


async def test_shutdown_ends_open_streams(tmp_path: Path) -> None:
    async with running_api(tmp_path) as api:
        response = await api.stream(await api.new_job(pages=1))
        await eventually(lambda: open_streams() == 1)
        start = time.monotonic()
        api.server.should_exit = True
        async with asyncio.timeout(5):
            text = await response.text()  # ends without a connection error
        # Tasks that do not end are cancelled after 2 s.
        assert time.monotonic() - start < 1.5
    assert text.startswith("event: stream_started")
    assert open_streams() == 0


# --- Status and operations ---


async def test_job_status(api: Api) -> None:
    job = await api.new_job(pages=3)
    await api.finish(job, 2, status="failed", error="render error")
    assert await api.client.job(job) == {
        "job_id": "job",
        "state": "processing",
        "total_pages": 3,
        "last_seq": 1,
        "in_order_through": 0,
        "highest_finished": 2,
        "done": 0,
        "degraded": 0,
        "failed": 1,
        "error": None,
        "created_at": 1.0,
    }
    async with api.http.get(f"{api.url}/v1/jobs/unknown") as response:
        assert response.status == 404


async def test_health_metrics_and_docs(api: Api) -> None:
    async def get(path: str) -> str:
        async with api.http.get(api.url + path) as response:
            assert response.status == 200
            return await response.text()

    assert json.loads(await get("/healthz")) == {"status": "ok"}
    await api.post(form(("a.pdf", PDF)))
    text = await get("/metrics")
    assert 'ocr_uploads_total{outcome="accepted"}' in text
    assert "ocr_open_streams 0.0" in text
    assert (
        float(text.split('ocr_rss_bytes{service="api"} ')[1].split("\n")[0])
        > 10_000_000
    )

    docs = json.loads(await get("/openapi.json"))
    schema = docs["paths"]["/evaluate"]["post"]["requestBody"]["content"][
        "application/json"
    ]
    node = docs
    for key in (
        schema["schema"]["properties"]["output"]["$ref"]
        .removeprefix("#/")
        .split("/")
    ):
        node = node[key.replace("~1", "/")]
    assert "pages" in node["properties"]


# --- Evaluation ---


def document(pages: int = 1, blocks: int = 3, tag: str = "paragraph") -> dict:
    return {
        "pages": [
            {
                "page_num": page,
                "blocks": [
                    {
                        "block_id": str(n),
                        "layout_tag": tag,
                        "reading_order": n + 1,
                        "text": f"t{n}",
                    }
                    for n in range(blocks)
                ],
            }
            for page in range(1, pages + 1)
        ]
    }


# Several seconds.
SLOW = {"output": document(30, 400), "ground_truth": document(30, 400, "list")}


async def test_evaluate(api: Api) -> None:
    perfect = await api.client.evaluate(document(2), document(2))
    assert perfect["document"]["cer"] == 0
    assert perfect["document"]["ted"] == {
        "distance": 0,
        "score": 1.0,
        "exact": True,
    }
    assert [page["page_num"] for page in perfect["pages"]] == [1, 2]
    missing = await api.client.evaluate(EMPTY, document())
    assert missing["document"]["cer"] == 1


async def test_evaluate_logs_the_trace_id(api: Api) -> None:
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(JsonFormatter("api"))
    app_logger = logging.getLogger("ocr_pipeline.api.app")
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    body = json.dumps({"output": EMPTY, "ground_truth": EMPTY})
    try:
        for headers in (
            {"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"},
            {},
        ):
            async with api.http.post(
                f"{api.url}/evaluate", data=body, headers=headers
            ) as response:
                assert response.status == 200
    finally:
        app_logger.removeHandler(handler)
        app_logger.setLevel(logging.NOTSET)
    given, made = [json.loads(line) for line in output.getvalue().splitlines()]
    assert (given["message"], given["trace_id"]) == ("evaluated", trace_id)
    assert len(made["trace_id"]) == 32
    assert made["trace_id"] != trace_id


@pytest.mark.parametrize(
    "body", [b"", b"not json", b"[]", b'{"output": {"pages": []}}']
)
async def test_evaluate_invalid_input(api: Api, body: bytes) -> None:
    async with api.http.post(f"{api.url}/evaluate", data=body) as response:
        assert response.status == 422
        assert (await response.json())["detail"]


async def test_evaluate_size_limit(tmp_path: Path) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        for _ in range(20):
            yield b" " * 100

    async with running_api(
        tmp_path, limits={"max_evaluate_bytes": 1000}
    ) as api:
        for body in (b" " * 1001, chunks()):
            async with api.http.post(
                f"{api.url}/evaluate", data=body
            ) as response:
                assert response.status == 413
        assert (await api.client.evaluate(EMPTY, EMPTY))["pages"] == []


async def test_evaluate_item_limit(tmp_path: Path) -> None:
    async with running_api(tmp_path, limits={"max_evaluate_items": 20}) as api:
        body = json.dumps(
            {"output": {"pages": [{"page_num": 1}] * 20}, "ground_truth": EMPTY}
        )
        async with api.http.post(f"{api.url}/evaluate", data=body) as response:
            assert response.status == 422
            assert "more than 20 pages" in (await response.json())["detail"]
        assert (await api.client.evaluate(EMPTY, EMPTY))["pages"] == []


async def test_failed_evaluations_free_their_body_at_once(api: Api) -> None:
    """An exception and its traceback can keep each other, and the body, until a
    garbage collection. That can be minutes away, and a few 10 MB bodies are
    enough to get the api killed."""
    body = b'{"output": "' + b"x" * 1_000_000 + b'"}'

    async def fail() -> None:
        async with api.http.post(f"{api.url}/evaluate", data=body) as response:
            assert response.status == 422

    await fail()
    gc.collect()
    gc.disable()
    tracemalloc.start()
    try:
        for _ in range(10):
            await fail()
        kept, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        gc.enable()
    # The executor holds on to the last one until the next request.
    assert kept < 2 * len(body)


async def test_evaluate_slow_body(tmp_path: Path) -> None:
    async with running_api(
        tmp_path, limits={"evaluate_body_timeout_s": 0.2}
    ) as api:
        reader, writer = await _send_headers(
            api, "/evaluate", "Content-Length: 100"
        )
        async with asyncio.timeout(5):
            assert b" 408 " in await reader.readline()
        writer.close()
        assert (await api.client.evaluate(EMPTY, EMPTY))["pages"] == []


async def test_evaluate_reads_one_body_at_a_time(api: Api) -> None:
    headers = ("Content-Length: 1000", "Expect: 100-continue")
    first_reader, first = await _send_headers(api, "/evaluate", *headers)
    # Sent when the api starts to read.
    assert b" 100 " in await first_reader.readline()
    await first_reader.readline()
    second_reader, second = await _send_headers(api, "/evaluate", *headers)
    third_reader, third = await _send_headers(api, "/evaluate", *headers)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.2):
            await second_reader.readline()

    second.close()  # leaves while it waits, so the third is next
    first.write(b"x" * 1000)
    async with asyncio.timeout(5):
        assert b" 422 " in await first_reader.readline()
        assert b" 100 " in await third_reader.readline()
    first.close()
    third.close()


async def test_a_client_that_left_is_not_scored(api: Api, monkeypatch) -> None:
    scored: list[bytes] = []
    release = asyncio.Event()

    async def score(self: EvaluationProcess, body: bytes) -> bytes:
        scored.append(body)
        await release.wait()
        return b"{}"

    monkeypatch.setattr(EvaluationProcess, "score", score)
    writers = []
    for name in (b"1", b"2", b"3"):
        _, writer = await _send_headers(api, "/evaluate", "Content-Length: 1")
        # Complete, so only the connection says that the client left.
        writer.write(name)
        writers.append(writer)
        await asyncio.sleep(0.05)
    writers[1].close()
    await asyncio.sleep(0.05)
    assert scored == [b"1"]
    release.set()
    await eventually(lambda: len(scored) == 2)
    assert scored == [b"1", b"3"]


async def test_streams_go_on_during_an_evaluation(api: Api) -> None:
    job = await api.new_job(pages=20)
    evaluation = asyncio.create_task(api.client.evaluate(**SLOW))
    await asyncio.sleep(0.2)
    delays = []
    events = api.client.events(job)
    await anext(events)
    for page in range(1, 21):
        start = time.monotonic()
        await api.finish(job, page)
        delays.append((await anext(events)).received_at - start)
    assert not evaluation.done()
    assert max(delays) < 0.2
    assert (await evaluation)["document"]["ted"]["score"] < 1


def _metrics_processes() -> list[psutil.Process]:
    children = psutil.Process().children()
    return [
        child for child in children if "spawn_main" in " ".join(child.cmdline())
    ]


async def test_a_dead_metrics_process_is_replaced(api: Api) -> None:
    await api.client.evaluate(EMPTY, EMPTY)
    evaluation = asyncio.create_task(
        api.http.post(f"{api.url}/evaluate", data=json.dumps(SLOW).encode())
    )
    await asyncio.sleep(0.5)
    [process] = _metrics_processes()
    assert not evaluation.done()
    process.kill()
    response = await evaluation
    assert response.status == 500
    assert await response.json() == {"detail": "The evaluation crashed."}
    assert (await api.client.evaluate(EMPTY, EMPTY))["pages"] == []

    # Killed while it does nothing: the next request must not pay for that.
    [process] = _metrics_processes()
    process.kill()
    await asyncio.sleep(0.2)
    assert (await api.client.evaluate(EMPTY, EMPTY))["pages"] == []


# --- The real process ---


@contextlib.asynccontextmanager
async def api_process(
    data_dir: Path,
) -> AsyncIterator[tuple[asyncio.subprocess.Process, str]]:
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "ocr_pipeline.api",
        env={
            **os.environ,
            "OCR_DATA_DIR": str(data_dir),
            "OCR_API_PORT": str(port),
        },
        stdout=asyncio.subprocess.DEVNULL,
    )
    try:
        async with aiohttp.ClientSession() as http, asyncio.timeout(20):
            while True:
                with contextlib.suppress(aiohttp.ClientError):
                    async with http.get(
                        f"http://127.0.0.1:{port}/healthz"
                    ) as response:
                        if response.status == 200:
                            break
                await asyncio.sleep(0.05)
        yield process, f"http://127.0.0.1:{port}"
    finally:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        await process.wait()


def test_little_file_data_waits_for_the_disk(
    tmp_path: Path, monkeypatch
) -> None:
    """Data that is not on the disk yet counts as memory in a container."""
    synced = []
    monkeypatch.setattr(
        uploads.os, "fsync", lambda fd: synced.append(os.fstat(fd).st_size)
    )
    form = uploads.FormWriter(
        "multipart/form-data; boundary=x", tmp_path / "job", max_files=1
    )
    form.write(
        b"--x\r\n"
        b'Content-Disposition: form-data; name="files"; filename="a"\r\n\r\n'
    )
    size, chunk = 0, b"%PDF-" + bytes(64 * 1024)
    for _ in range(81):  # does not end on a sync
        form.write(chunk)
        size += len(chunk)
        assert size - (
            synced[-1] if synced else 0
        ) < uploads.SYNC_EVERY_BYTES + len(chunk)
    form.write(b"\r\n--x--\r\n")
    assert form.finish() == ["a"]
    assert synced[-1] == size  # the end of the file too


def test_receive_buffer_is_small(tmp_path: Path) -> None:
    """On Linux, connections inherit it. `scripts/memory_test.py` checks the
    effect there."""
    with listen(
        create_server(Settings(data_dir=tmp_path, api_port=0))
    ) as listener:
        size = listener.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
    assert size <= 2 * RECEIVE_BUFFER_BYTES  # Linux doubles the value


async def test_memory_with_50_uploads_at_once(tmp_path: Path) -> None:
    size = 5 * 1024 * 1024
    document_path = tmp_path / "upload.pdf"
    document_path.write_bytes(PDF + os.urandom(size))
    async with (
        api_process(tmp_path / "data") as (process, url),
        PipelineClient(url) as client,
    ):
        api = psutil.Process(process.pid)
        await client.evaluate(EMPTY, EMPTY)  # the metrics process is loaded
        idle = api.memory_info().rss
        peak = idle
        jobs = asyncio.gather(
            *(client.submit([document_path]) for _ in range(50))
        )
        while not jobs.done():
            peak = max(peak, api.memory_info().rss)
            await asyncio.sleep(0.005)
        saved = [
            path.stat().st_size
            for path in (tmp_path / "data/uploads").glob("*/file-0")
        ]
        assert len(set(await jobs)) == 50
        assert Counter(saved) == {len(PDF) + size: 50}
        total = peak + sum(child.memory_info().rss for child in api.children())
    mb = 1024 * 1024
    print(
        f"api {idle / mb:.0f} MB idle, {peak / mb:.0f} MB peak, "
        f"{total / mb:.0f} MB in total"
    )
    assert peak - idle < 75 * mb  # the uploads are 250 MB


async def test_sigterm_and_sigkill_leave_no_process(tmp_path: Path) -> None:
    async with (
        api_process(tmp_path) as (process, url),
        aiohttp.ClientSession() as http,
    ):
        children = psutil.Process(process.pid).children()
        # The metrics process, and Python's own helper for `spawn`.
        assert len(children) == 2
        db = await Database.open(tmp_path / "pipeline.db")
        await db.run(Store.create_job, NewJob("job", "trace", []), 1.0)
        await db.close()
        stream = await http.get(f"{url}/v1/jobs/job/events")
        process.terminate()
        async with asyncio.timeout(5):
            await process.wait()
        assert await stream.read() == b""
        await eventually(
            lambda: not any(child.is_running() for child in children)
        )
    async with api_process(tmp_path) as (process, _):
        children = psutil.Process(process.pid).children()
        process.kill()
        await eventually(
            lambda: not any(child.is_running() for child in children)
        )
