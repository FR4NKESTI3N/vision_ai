"""The worker against the real mock models, a real database file and real render
processes.

The tests play the api: they save the files and create the jobs. The worker runs
inside the test, or as its own process where it has to be killed.
"""

import asyncio
import contextlib
import inspect
import json
import os
import shutil
import signal
import sqlite3
import sys
import time
import uuid
from asyncio.subprocess import Process
from collections.abc import AsyncIterator, Callable, Iterator
from pathlib import Path

import aiohttp
import psutil
import pytest
from aiohttp.test_utils import unused_port
from PIL import Image
from prometheus_client import REGISTRY
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfgen.canvas import Canvas

from ocr_pipeline.config import Settings
from ocr_pipeline.documents.render_pool import RenderFailed, RenderPool
from ocr_pipeline.model_client import CallFailed, ModelClient
from ocr_pipeline.schemas import EventType, JobState, PageResult
from ocr_pipeline.store import JobStatus, NewJob, Store, StoredFile
from ocr_pipeline.testdocs.draw import write_images, write_pdf
from ocr_pipeline.testdocs.truth import DocSpec
from ocr_pipeline.throttle import Throttle
from ocr_pipeline.worker import app
from ocr_pipeline.worker import database as worker_database
from ocr_pipeline.worker.app import run_worker
from ocr_pipeline.worker.database import WorkerDatabase
from ocr_pipeline.worker.render_turns import Priority, RenderTurns
from ocr_pipeline.worker_metrics import BREAKER_STATE

FAST = {
    "rate_limit": 1000,
    "latency_min_s": 0.0,
    "latency_max_s": 0.02,
    "failure_rate": 0.0,
}
ALWAYS_FAIL = {"failure_rate": 1.0, "hang_share": 0.0}
ALWAYS_HANG = {"failure_rate": 1.0, "hang_share": 1.0}


# --- Processes ---


async def start_process(module: str, **env: object) -> Process:
    variables = {name: str(value) for name, value in env.items()}
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        module,
        env=os.environ | variables,
        stdout=asyncio.subprocess.DEVNULL,
    )


async def until(condition: Callable[[], object], timeout_s: float = 15) -> None:
    """Wait until the condition holds. It may be an async function."""
    async with asyncio.timeout(timeout_s):
        while True:
            result = condition()
            if await result if inspect.isawaitable(result) else result:
                return
            await asyncio.sleep(0.01)


class Mock:
    """The mock models, running as their own process."""

    def __init__(self, port: int, http: aiohttp.ClientSession) -> None:
        self.url = f"http://127.0.0.1:{port}"
        self._http = http

    async def wait_until_ready(self) -> None:
        async with asyncio.timeout(15):
            while True:
                with contextlib.suppress(aiohttp.ClientError):
                    async with self._http.get(f"{self.url}/healthz"):
                        return
                await asyncio.sleep(0.05)

    async def control(self, **changes: dict[str, float]) -> None:
        async with self._http.post(
            f"{self.url}/control", json=changes
        ) as response:
            assert response.status == 200, await response.text()

    async def calls(self, job_id: str, stage: str) -> dict[int, dict[str, int]]:
        """Call counts per page."""
        async with self._http.get(
            f"{self.url}/stats", params={"job_id": job_id}
        ) as response:
            pages = (await response.json())[stage]["pages"]
        return {int(page): counts for page, counts in pages.items()}

    async def requests(self, job_id: str, stage: str) -> dict[int, int]:
        return {
            page: c["requests"]
            for page, c in (await self.calls(job_id, stage)).items()
        }


@pytest.fixture
async def mock() -> AsyncIterator[Mock]:
    port = unused_port()
    process = await start_process(
        "ocr_pipeline.mock_models", OCR_MOCK_PORT=port
    )
    try:
        async with aiohttp.ClientSession() as http:
            mock = Mock(port, http)
            await mock.wait_until_ready()
            await mock.control(layout=FAST, vlm=FAST)
            yield mock
    finally:
        process.kill()
        await process.wait()


# --- Jobs ---


class Jobs:
    """What the api does, on its own database connection."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        settings.uploads_dir.mkdir(parents=True)
        self.store = Store(settings.db_path)

    def folder(self, job_id: str) -> Path:
        return self.settings.uploads_dir / job_id

    def create(self, *files: Path) -> str:
        job_id = uuid.uuid4().hex
        self.folder(job_id).mkdir()
        stored = []
        for index, file in enumerate(files):
            path = self.folder(job_id) / f"file-{index}"
            if file.is_fifo():
                os.mkfifo(path)
            else:
                shutil.copy(file, path)
            stored.append(StoredFile(file.name, str(path)))
        self.store.create_job(NewJob(job_id, "ab" * 16, stored), time.time())
        return job_id

    def status(self, job_id: str) -> JobStatus:
        status = self.store.job_status(job_id)
        assert status
        return status

    def finished_pages(self, job_id: str) -> int:
        return len(self.pages(job_id))

    async def ended(self, job_id: str, timeout_s: float = 20) -> JobStatus:
        await until(
            lambda: self.status(job_id).state is not JobState.PROCESSING,
            timeout_s,
        )
        return self.status(job_id)

    async def upload_deleted(self, job_id: str) -> None:
        await until(lambda: not self.folder(job_id).exists(), 2)

    def pages(self, job_id: str) -> dict[int, tuple[PageResult, str | None]]:
        """Result and error of each finished page. Fails if a page finished
        twice."""
        found: dict[int, tuple[PageResult, str | None]] = {}
        for event in self.store.events_after(job_id, 0, 1000):
            if event.type is EventType.PAGE_COMPLETED:
                assert event.page_num is not None and event.result is not None
                assert event.page_num not in found
                found[event.page_num] = (
                    PageResult.model_validate_json(event.result),
                    event.error,
                )
        return found

    def attempts(self, job_id: str) -> list[int]:
        with contextlib.closing(sqlite3.connect(self.settings.db_path)) as db:
            query = "SELECT attempts FROM pages JOIN jobs USING (job_no) WHERE job_id = ?"  # noqa: E501
            return [attempts for (attempts,) in db.execute(query, (job_id,))]


@pytest.fixture
def settings(tmp_path: Path, mock: Mock) -> Settings:
    """Fast, but with the same rules. Tests change single values."""
    settings = Settings(data_dir=tmp_path / "data", worker_port=unused_port())
    settings.layout.url = f"{mock.url}/v1/predict/layout"
    settings.vlm.url = f"{mock.url}/v1/predict/vlm"
    for endpoint in (settings.layout, settings.vlm):
        endpoint.rate_per_s = 200
        endpoint.burst = 5
        endpoint.retry_base_s = 0.02
    return settings


@pytest.fixture
def jobs(settings: Settings) -> Iterator[Jobs]:
    jobs = Jobs(settings)
    yield jobs
    jobs.store.close()


@contextlib.asynccontextmanager
async def running_worker(
    settings: Settings,
) -> AsyncIterator[asyncio.Task[None]]:
    # Metrics are global, so this could be from another test.
    BREAKER_STATE.labels("vlm").set(0)
    worker = asyncio.create_task(run_worker(settings))
    try:
        yield worker
        assert not worker.done(), worker
    finally:
        worker.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker


def pdf(folder: Path, pages: int, seed: int = 1) -> Path:
    spec = DocSpec(seed, pages)
    write_pdf(spec, folder / spec.file_name)
    return folder / spec.file_name


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0


# --- Normal work ---


async def test_jobs_run_end_to_end_with_one_call_per_page(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    spec = DocSpec(2, 3)
    job = jobs.create(pdf(tmp_path, 12))
    image_job = jobs.create(*write_images(spec, tmp_path))
    async with running_worker(settings):
        status = await jobs.ended(job)
        assert (
            status.done,
            status.degraded,
            status.failed,
            status.total_pages,
        ) == (12, 0, 0, 12)
        assert (await jobs.ended(image_job)).done == 3
        await jobs.upload_deleted(job)
        await jobs.upload_deleted(image_job)

    for page, (result, error) in jobs.pages(job).items():
        assert (result.page_num, result.status, result.confidence, error) == (
            (page, "done", "high", None)
        )
        assert result.blocks and all(
            block.text is not None for block in result.blocks
        )
        # A4 at 100 DPI: boxes are in layout's pixels.
        assert result.image_height == 1169
    for job_id, pages in ((job, 12), (image_job, 3)):
        for stage in ("layout", "vlm"):
            once = dict.fromkeys(range(1, pages + 1), 1)
            assert await mock.requests(job_id, stage) == once


async def test_every_tiff_frame_is_a_page(
    jobs: Jobs, settings: Settings, tmp_path: Path
) -> None:
    frames = [Image.new("L", (300, 200), 50 * n) for n in range(1, 4)]
    frames[0].save(
        tmp_path / "scan.tif", save_all=True, append_images=frames[1:]
    )
    frames[0].save(tmp_path / "last.png")
    job = jobs.create(tmp_path / "scan.tif", tmp_path / "last.png")
    async with running_worker(settings):
        assert (await jobs.ended(job)).done == 4


async def test_health_and_metrics(
    jobs: Jobs,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "METRICS_INTERVAL_S", 0.05)
    url = f"http://127.0.0.1:{settings.worker_port}"
    async with running_worker(settings), aiohttp.ClientSession() as http:
        await jobs.ended(jobs.create(pdf(tmp_path, 2)))
        await asyncio.sleep(0.2)
        async with http.get(f"{url}/healthz") as response:
            assert await response.json() == {"status": "ok"}
        async with http.get(f"{url}/metrics") as response:
            text = await response.text()
    for line in (
        'ocr_queue_depth{stage="vlm"} 0.0',
        'ocr_send_rate{model="layout"} 200.0',
        'ocr_breaker_state{model="vlm"} 0.0',
        'ocr_rss_bytes{service="worker"}',
        'ocr_pages_total{status="done"}',
    ):
        assert line in text


async def test_start_deletes_uploads_of_ended_jobs_only(
    jobs: Jobs, settings: Settings, tmp_path: Path
) -> None:
    ended = jobs.create(pdf(tmp_path, 1))
    jobs.store.fail_job(
        ended, "as if the worker died before it deleted the files"
    )
    jobs.folder("just-uploaded.part").mkdir()
    async with running_worker(settings):
        await jobs.upload_deleted(ended)
        await jobs.ended(jobs.create(pdf(tmp_path, 1)))
    assert os.listdir(settings.uploads_dir) == ["just-uploaded.part"]


async def test_a_page_that_finishes_during_the_queue_query_is_not_called_again(
    jobs: Jobs,
    mock: Mock,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = WorkerDatabase.run

    async def slow_queue(self, method, *args, **kwargs):
        result = await run(self, method, *args, **kwargs)
        if method is Store.ready_pages:
            # The result is old by the time the stage sees it.
            await asyncio.sleep(0.05)
        return result

    monkeypatch.setattr(WorkerDatabase, "run", slow_queue)
    job = jobs.create(pdf(tmp_path, 15))
    async with running_worker(settings):
        assert (await jobs.ended(job)).done == 15
    for stage in ("layout", "vlm"):
        assert set((await mock.requests(job, stage)).values()) == {1}


async def test_nothing_is_read_between_the_token_and_the_call(
    jobs: Jobs,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    steps: list[str] = []

    def record(owner: type, name: str) -> None:
        original = getattr(owner, name)

        def recorded(*args):
            steps.append(name)
            return original(*args)

        monkeypatch.setattr(owner, name, recorded)

    settings.vlm.max_in_flight = 1
    job = jobs.create(pdf(tmp_path, 3))
    record(Store, "layout_result")
    record(ModelClient, "vlm")
    acquire = Throttle.acquire

    async def recorded_acquire(self):
        await acquire(self)
        if self._name == "vlm":
            steps.append("token")

    monkeypatch.setattr(Throttle, "acquire", recorded_acquire)
    async with running_worker(settings):
        assert (await jobs.ended(job)).done == 3
    assert steps == ["layout_result", "token", "vlm"] * 3


# --- Failures of the models ---


async def test_layout_failures_end_in_failed(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    await mock.control(layout=ALWAYS_FAIL)
    job = jobs.create(pdf(tmp_path, 3))
    async with running_worker(settings):
        status = await jobs.ended(job)
    assert (status.state, status.failed) == (JobState.COMPLETED, 3)
    assert await mock.requests(job, "layout") == {1: 8, 2: 8, 3: 8}
    assert await mock.requests(job, "vlm") == {}
    for result, error in jobs.pages(job).values():
        assert (result.status, result.confidence, result.blocks) == (
            "failed",
            "low",
            [],
        )
        assert error == "The layout model call failed: http_500."


async def test_vlm_failures_end_in_degraded_with_the_layout_result(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    await mock.control(vlm=ALWAYS_HANG)
    settings.vlm.timeout_s = 0.2
    # 9 failed calls, so the breaker stays closed.
    job = jobs.create(pdf(tmp_path, 3))
    async with running_worker(settings):
        assert (await jobs.ended(job)).degraded == 3
    assert await mock.requests(job, "vlm") == {1: 3, 2: 3, 3: 3}
    for result, error in jobs.pages(job).values():
        assert (result.status, result.confidence) == ("degraded", "low")
        assert result.blocks and all(
            b.bbox and b.text is None for b in result.blocks
        )
        assert error == "The vlm model call failed: timeout."


async def test_a_refused_request_is_not_repeated(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    # The name says 2 pages, so the mock answers page 3 with a 400.
    file = pdf(tmp_path, 3).rename(tmp_path / DocSpec(1, 2).file_name)
    job = jobs.create(file)
    async with running_worker(settings):
        status = await jobs.ended(job)
    assert (status.done, status.failed) == (2, 1)
    assert await mock.requests(job, "layout") == {1: 1, 2: 1, 3: 1}


async def test_a_429_spike_slows_us_down_and_costs_no_page(
    jobs: Jobs,
    mock: Mock,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "METRICS_INTERVAL_S", 0.02)
    settings.vlm.rate_per_s = 40
    settings.throttle.recovery_per_s = 0.25

    def send_rate() -> float:
        return metric("ocr_send_rate", model="vlm")

    job = jobs.create(pdf(tmp_path, 60))
    retries_before = metric(
        "ocr_retries_total", model="vlm", reason="rate_limited"
    )
    async with running_worker(settings):
        await until(lambda: jobs.finished_pages(job) >= 10)
        assert send_rate() == 40
        await mock.control(vlm={"rate_limit": 4})
        await until(lambda: send_rate() <= 20)
        await asyncio.sleep(1.5)
        await mock.control(vlm={"rate_limit": 1000})
        status = await jobs.ended(job)
        await until(lambda: send_rate() == 40)

    assert (status.done, status.degraded, status.failed) == (60, 0, 0)
    assert set(jobs.attempts(job)) == {0}
    assert (
        metric("ocr_retries_total", model="vlm", reason="rate_limited")
        == retries_before
    )
    calls = (await mock.calls(job, "vlm")).values()
    rejected = sum(page["rate_limited"] for page in calls)
    assert 0 < rejected < 60  # not a tight loop
    assert all(page["requests"] == page["rate_limited"] + 1 for page in calls)


# --- Circuit breaker ---


async def test_failed_probes_cost_no_attempt_and_the_page_survives_an_outage(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    settings.vlm.max_attempts = 2
    settings.breaker.min_calls = 1
    settings.breaker.probe_interval_s = 0.1
    await mock.control(vlm=ALWAYS_FAIL)
    job = jobs.create(pdf(tmp_path, 1))

    async def calls_failed(count: int) -> bool:
        return (await mock.requests(job, "vlm")).get(1, 0) >= count

    async def got_429() -> bool:
        return (await mock.calls(job, "vlm"))[1]["rate_limited"] > 0

    async with running_worker(settings):
        await until(lambda: calls_failed(6))
        # A 429 to a probe tells us nothing. The next probe must still come.
        await mock.control(vlm={"rate_limit": 0})
        await until(got_429)
        # Only the first failure, which opened the breaker.
        assert jobs.attempts(job) == [1]
        await mock.control(vlm=FAST)
        assert (await jobs.ended(job)).done == 1


async def test_pages_waiting_for_a_token_go_back_when_the_breaker_opens(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    settings.breaker.min_calls = 1
    settings.vlm.rate_per_s = 10
    settings.vlm.burst = 1
    await mock.control(vlm=ALWAYS_FAIL)
    job = jobs.create(pdf(tmp_path, 8))
    async with running_worker(settings):
        await until(lambda: sum(jobs.attempts(job)) > 0)
        await asyncio.sleep(1)  # enough for a token for each of them
        assert sum((await mock.requests(job, "vlm")).values()) == 1
        assert sorted(jobs.attempts(job)) == [0] * 7 + [1]


async def test_pages_wait_during_an_outage_and_continue_after_it(
    jobs: Jobs,
    mock: Mock,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "METRICS_INTERVAL_S", 0.02)
    settings.breaker.probe_interval_s = 0.3
    settings.vlm.max_in_flight = 12
    settings.vlm.retry_base_s = 1.0  # longer than it takes to open the breaker
    await mock.control(vlm=ALWAYS_FAIL)
    job = jobs.create(pdf(tmp_path, 30))
    async with running_worker(settings):
        await until(lambda: metric("ocr_breaker_state", model="vlm") > 0)
        await asyncio.sleep(0.2)  # calls that were in flight
        before = sum((await mock.requests(job, "vlm")).values())
        await asyncio.sleep(1)
        probes = sum((await mock.requests(job, "vlm")).values()) - before
        assert 2 <= probes <= 4
        assert jobs.finished_pages(job) == 0

        await mock.control(vlm=FAST)
        await until(lambda: jobs.finished_pages(job) > 0)
        assert (await jobs.ended(job)).done == 30
        await asyncio.sleep(0.05)
        # Restarted at half of 200.
        assert 100 <= metric("ocr_send_rate", model="vlm") < 150


async def test_a_long_outage_degrades_every_waiting_page(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    settings.breaker.probe_interval_s = 0.2
    settings.breaker.outage_limit_s = 0.7
    # Pages that failed once wait up to 1,000 s for their retry. They must not
    # be skipped.
    settings.vlm.retry_base_s = settings.throttle.retry_delay_cap_s = 1000
    await mock.control(vlm={"latency_min_s": 2.5, "latency_max_s": 2.5})
    slow_job = jobs.create(pdf(tmp_path, 1, seed=1))

    async def answered() -> bool:
        return (await mock.calls(slow_job, "vlm"))[1]["answered"] > 0

    async with running_worker(settings):
        await until(lambda: mock.requests(slow_job, "vlm"))
        await mock.control(vlm=ALWAYS_FAIL)
        job = jobs.create(pdf(tmp_path, 40, seed=2))
        assert (await jobs.ended(job)).degraded == 40
        assert (await jobs.ended(slow_job)).degraded == 1
        for result, _ in jobs.pages(job).values():
            assert result.blocks and result.confidence == "low"

        # A page that comes later is not degraded without a new probe.
        await mock.control(vlm=FAST)
        later = jobs.create(pdf(tmp_path, 2, seed=3))
        assert (await jobs.ended(later)).done == 2

        # The answer to the old call was too late.
        await until(answered)
        await asyncio.sleep(0.1)
        assert jobs.status(slow_job).done == 0


async def test_render_failures_do_not_open_the_breaker(
    jobs: Jobs,
    mock: Mock,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    render = RenderPool.render

    async def broken_page_1(self, path, file_page, dpi):
        if (file_page, dpi) == (1, settings.vlm.dpi):
            raise RenderFailed("Reading the file crashed.")
        return await render(self, path, file_page, dpi)

    monkeypatch.setattr(RenderPool, "render", broken_page_1)
    settings.breaker.min_calls = 1
    settings.breaker.probe_interval_s = 60
    job = jobs.create(pdf(tmp_path, 5))
    async with running_worker(settings):
        status = await jobs.ended(job)
    assert (status.done, status.degraded) == (4, 1)
    assert jobs.pages(job)[1][1] == "Reading the file crashed."


@pytest.mark.parametrize(
    ("reason", "opens"),
    [
        ("http_400", False),
        ("http_413", False),
        ("http_422", False),
        ("http_401", True),
    ],
)
async def test_only_a_refused_page_does_not_open_the_breaker(
    jobs: Jobs,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    reason: str,
    opens: bool,
) -> None:
    vlm = ModelClient.vlm

    async def refuse_page_1(self, call, image, blocks):
        if call.page_num == 1:
            return CallFailed(reason, can_retry=False)
        return await vlm(self, call, image, blocks)

    monkeypatch.setattr(ModelClient, "vlm", refuse_page_1)
    settings.breaker.min_calls = 1
    settings.breaker.probe_interval_s = 0.2
    job = jobs.create(pdf(tmp_path, 5))
    async with running_worker(settings):
        status = await jobs.ended(job)
    assert (status.done, status.degraded) == (4, 1)
    assert ("breaker opened" in caplog.text) == opens


# --- Bad files ---


async def test_files_that_cannot_be_processed_fail_the_job(
    jobs: Jobs, settings: Settings, tmp_path: Path
) -> None:
    settings.limits.max_pages_per_job = 5
    settings.render.count_timeout_s = 1.0
    (tmp_path / "text.pdf").write_text("no PDF at all")
    canvas = Canvas(
        str(tmp_path / "locked.pdf"), encrypt=StandardEncryption("secret")
    )
    canvas.showPage()
    canvas.save()
    os.mkfifo(tmp_path / "hangs.pdf")  # reading it never ends
    image = tmp_path / "ok.png"
    Image.new("L", (100, 100)).save(image)

    expected = {
        jobs.create(tmp_path / "text.pdf"): "text.pdf: ",
        jobs.create(
            tmp_path / "locked.pdf"
        ): "locked.pdf: The PDF is password protected.",
        jobs.create(
            tmp_path / "hangs.pdf"
        ): "hangs.pdf: Reading the file took too long.",
        jobs.create(pdf(tmp_path, 6)): "The document has more than 5 pages.",
        jobs.create(*[image] * 6): "The document has more than 5 pages.",
        jobs.create(image, tmp_path / "text.pdf"): "text.pdf: ",
    }
    good = jobs.create(pdf(tmp_path, 5))
    async with running_worker(settings):
        for job, reason in expected.items():
            status = await jobs.ended(job)
            assert status.state is JobState.FAILED
            assert status.error and status.error.startswith(reason)
            assert [e.type for e in jobs.store.events_after(job, 0, 10)] == [
                EventType.JOB_FAILED
            ]
            await jobs.upload_deleted(job)
        assert (await jobs.ended(good)).done == 5


# --- Our own errors ---


async def test_an_unexpected_error_costs_one_page_and_no_slot(
    jobs: Jobs,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    layout = ModelClient.layout

    async def bug_on_page_2(self, call, image):
        if call.page_num == 2:
            raise ZeroDivisionError("a bug")
        return await layout(self, call, image)

    monkeypatch.setattr(ModelClient, "layout", bug_on_page_2)
    settings.layout.max_in_flight = 1  # one leaked slot would stop the stage
    job = jobs.create(pdf(tmp_path, 4))
    async with running_worker(settings):
        status = await jobs.ended(job)
    assert (status.done, status.failed) == (3, 1)
    assert jobs.pages(job)[2][1] == "Internal error."
    assert "ZeroDivisionError: a bug" in caplog.text


async def test_an_unreadable_layout_result_fails_only_its_page(
    jobs: Jobs,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_layout = Store.save_layout

    def damage_page_1(self, job_id, page_num, layout, now):
        saved = b"{}" if page_num == 1 else layout
        return save_layout(self, job_id, page_num, saved, now)

    damage_page_1.__name__ = "save_layout"
    monkeypatch.setattr(Store, "save_layout", damage_page_1)
    job = jobs.create(pdf(tmp_path, 3))
    async with running_worker(settings):
        status = await jobs.ended(job)
    assert (status.done, status.failed) == (2, 1)
    result, error = jobs.pages(job)[1]
    assert (result.status, error) == ("failed", "Internal error.")


async def test_a_failed_save_is_repeated_without_a_new_model_call(
    jobs: Jobs,
    mock: Mock,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_database, "RETRY_AFTER_S", (0.01, 0.01))
    save_layout = Store.save_layout
    failures = 2

    def locked_twice(self, *args):
        nonlocal failures
        if failures:
            failures -= 1
            raise sqlite3.OperationalError("database is locked")
        return save_layout(self, *args)

    locked_twice.__name__ = "save_layout"
    monkeypatch.setattr(Store, "save_layout", locked_twice)
    job = jobs.create(pdf(tmp_path, 1))
    async with running_worker(settings):
        assert (await jobs.ended(job)).done == 1
    assert failures == 0
    assert await mock.requests(job, "layout") == {1: 1}


async def test_a_database_that_keeps_failing_ends_the_worker(
    jobs: Jobs,
    settings: Settings,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_database, "RETRY_AFTER_S", (0.01, 0.01))

    def broken(self, *args):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(Store, "save_layout", broken)
    jobs.create(pdf(tmp_path, 1))
    with pytest.RaisesGroup(
        pytest.RaisesExc(sqlite3.OperationalError), flatten_subgroups=True
    ):
        async with asyncio.timeout(15):
            await run_worker(settings)


# --- Crash, lock and shutdown, with the worker as its own process ---


def environment(settings: Settings, port: int) -> dict[str, object]:
    def group(name: str) -> str:
        return json.dumps(getattr(settings, name).model_dump())

    names = ("layout", "vlm", "throttle", "breaker", "render")
    return {
        "OCR_DATA_DIR": settings.data_dir,
        "OCR_WORKER_PORT": port,
        **{f"OCR_{name.upper()}": group(name) for name in names},
    }


async def health(port: int) -> str | None:
    with contextlib.suppress(aiohttp.ClientError):
        async with (
            aiohttp.ClientSession() as http,
            http.get(f"http://127.0.0.1:{port}/healthz") as response,
        ):
            status: str = (await response.json())["status"]
            return status
    return None


async def healthy(port: int, status: str) -> None:
    async def matches() -> bool:
        return await health(port) == status

    await until(matches)


async def test_after_a_sigkill_only_calls_in_progress_are_repeated(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    await mock.control(vlm={"latency_min_s": 0.3, "latency_max_s": 0.6})
    settings.vlm.max_in_flight = 6
    env = environment(settings, settings.worker_port)
    job = jobs.create(pdf(tmp_path, 30))

    worker = await start_process("ocr_pipeline.worker", **env)
    try:
        await until(lambda: jobs.finished_pages(job) >= 12)
        children = psutil.Process(worker.pid).children(recursive=True)
        worker.kill()
        await worker.wait()
        finished = set(jobs.pages(job))
        calls_before = await mock.requests(job, "vlm")
        assert 12 <= len(finished) < 30
        in_progress = set(calls_before) - finished
        assert in_progress
        psutil.wait_procs(children, timeout=3)
        assert not any(child.is_running() for child in children)

        worker = await start_process("ocr_pipeline.worker", **env)
        status = await jobs.ended(job)
        assert (status.done, status.last_seq) == (30, 31)
        # Also checks that none finished twice.
        assert len(jobs.pages(job)) == 30
    finally:
        worker.kill()
        await worker.wait()

    layout, vlm = await mock.calls(job, "layout"), await mock.calls(job, "vlm")
    assert {page for page in finished if vlm[page]["requests"] != 1} == set()
    assert {
        page for page, calls in vlm.items() if calls["requests"] > 1
    } <= in_progress
    assert {calls["work_done"] for calls in vlm.values()} == {1}
    assert {calls["work_done"] for calls in layout.values()} == {1}


async def test_a_second_worker_waits_and_sigterm_is_quick(
    jobs: Jobs, mock: Mock, settings: Settings, tmp_path: Path
) -> None:
    await mock.control(vlm={"latency_min_s": 1.0, "latency_max_s": 1.0})
    ports = unused_port(), unused_port()
    first = await start_process(
        "ocr_pipeline.worker", **environment(settings, ports[0])
    )
    second = None

    async def all_calls_sent() -> bool:
        return len(await mock.requests(job, "vlm")) == 5

    try:
        await healthy(ports[0], "ok")
        second = await start_process(
            "ocr_pipeline.worker", **environment(settings, ports[1])
        )
        await healthy(ports[1], "waiting for another worker to stop")

        job = jobs.create(pdf(tmp_path, 5))
        await until(all_calls_sent)  # stop it in the middle of its calls
        assert await health(ports[1]) == "waiting for another worker to stop"

        stopping = time.monotonic()
        first.send_signal(signal.SIGTERM)
        assert await first.wait() == 0
        assert time.monotonic() - stopping < 3

        assert (await jobs.ended(job)).done == 5  # by the second worker
        assert await health(ports[1]) == "ok"
        assert {
            c["work_done"] for c in (await mock.calls(job, "vlm")).values()
        } == {1}
    finally:
        for process in (first, second):
            if process and process.returncode is None:
                process.kill()
                await process.wait()


# It depends on the moment. Before the fix, about 1 SIGTERM in 3 found a process
# in the middle of sending, so we try several times. A database error takes
# longer to give up, so only once.
@pytest.mark.parametrize(
    ("stop", "times"), [("sigterm", 5), ("database error", 1)]
)
async def test_the_worker_exits_while_large_pages_are_rendered(
    jobs: Jobs, settings: Settings, tmp_path: Path, stop: str, times: int
) -> None:
    """Killing a render process while it sends a large JPEG must not leave us
    waiting for it."""
    noise = tmp_path / "noise.png"
    # A JPEG of several MB.
    Image.effect_noise((1700, 2200), 90).convert("RGB").save(noise)
    for _ in range(2):
        jobs.create(*[noise] * 100)
    settings.render.processes = 6  # more chances to be in the middle of sending
    settings.render.jpeg_quality = 100
    env = environment(settings, settings.worker_port)
    for _ in range(times):
        worker = await start_process("ocr_pipeline.worker", **env)
        try:
            await healthy(settings.worker_port, "ok")
            await asyncio.sleep(0.6)
            if stop == "sigterm":
                worker.send_signal(signal.SIGTERM)
            else:
                jobs.store._db.execute("ALTER TABLE pages RENAME TO broken")
            # Database calls are repeated for 2.6 s first.
            async with asyncio.timeout(8):
                assert await worker.wait() == (0 if stop == "sigterm" else 1)
        finally:
            if worker.returncode is None:
                worker.kill()
                await worker.wait()
            if stop != "sigterm":
                jobs.store._db.execute("ALTER TABLE broken RENAME TO pages")


# --- Turns for the render processes ---


class NoPool:
    """RenderTurns only passes the pool on."""


async def test_page_counts_get_the_next_render_process() -> None:
    turns = RenderTurns(NoPool(), processes=1)  # type: ignore[arg-type]
    order: list[str] = []

    async def use(name: str, priority: Priority) -> None:
        async with turns.turn(priority):
            order.append(name)
            await asyncio.sleep(0)

    async with asyncio.TaskGroup() as tasks:
        for name in ("page 1", "page 2", "page 3"):
            tasks.create_task(use(name, Priority.RENDER_PAGE))
        for name in ("count 1", "count 2"):
            tasks.create_task(use(name, Priority.COUNT_PAGES))
    assert order == ["page 1", "count 1", "count 2", "page 2", "page 3"]


async def test_cancelled_tasks_do_not_lose_render_turns() -> None:
    turns = RenderTurns(NoPool(), processes=2)  # type: ignore[arg-type]

    async def use() -> None:
        async with turns.turn(Priority.RENDER_PAGE):
            await asyncio.sleep(0)

    # Cancel while waiting, right after getting the turn, and while using it.
    for steps in range(6):
        tasks = [asyncio.create_task(use()) for _ in range(8)]
        for _ in range(steps):
            await asyncio.sleep(0)
        for task in tasks[::2]:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        both = (
            turns.turn(Priority.RENDER_PAGE),
            turns.turn(Priority.RENDER_PAGE),
        )
        async with asyncio.timeout(1), both[0], both[1]:
            pass
