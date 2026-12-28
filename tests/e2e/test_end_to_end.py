"""The three services as real processes on free ports, used through the HTTP
api."""

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Iterator
from pathlib import Path
from typing import Any

import aiohttp
import pytest
from aiohttp.test_utils import unused_port

from ocr_pipeline.client import PageAssembler, PipelineClient, StreamEvent
from ocr_pipeline.schemas import EventType
from ocr_pipeline.testdocs.draw import write_images, write_pdf
from ocr_pipeline.testdocs.truth import DocSpec, truth_document

pytestmark = pytest.mark.e2e

START_TIMEOUT_S = 20
SERVICES = ("mock_models", "worker", "api")


def wait_until_healthy(process: subprocess.Popen[bytes], port: int) -> None:
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        assert process.poll() is None, (
            f"{process.args!r} ended with {process.returncode}"
        )
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/healthz", timeout=1
            ):
                return
        except (urllib.error.URLError, OSError):
            time.sleep(0.05)
    pytest.fail(f"{process.args!r} did not get healthy")


@pytest.fixture(scope="module")
def api_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    """Starts everything once. The model limits are higher than the real ones,
    to save time."""
    ports = {service: unused_port() for service in SERVICES}
    mock_url = f"http://127.0.0.1:{ports['mock_models']}"
    env = os.environ | {
        "OCR_DATA_DIR": str(tmp_path_factory.mktemp("data")),
        "OCR_API_PORT": str(ports["api"]),
        "OCR_WORKER_PORT": str(ports["worker"]),
        "OCR_MOCK_PORT": str(ports["mock_models"]),
        "OCR_LAYOUT__URL": f"{mock_url}/v1/predict/layout",
        "OCR_VLM__URL": f"{mock_url}/v1/predict/vlm",
        "OCR_VLM__RATE_PER_S": "50",
        "OCR_VLM__RETRY_BASE_S": "0.1",
    }
    processes = [
        subprocess.Popen(
            [sys.executable, "-m", f"ocr_pipeline.{service}"], env=env
        )
        for service in SERVICES
    ]
    try:
        for service, process in zip(SERVICES, processes, strict=True):
            wait_until_healthy(process, ports[service])
        control = urllib.request.Request(
            f"{mock_url}/control",
            data=b'{"vlm": {"rate_limit": 100, "failure_rate": 0}, '
            b'"layout": {"failure_rate": 0}}',
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(control).close()
        yield f"http://127.0.0.1:{ports['api']}"
        for process in processes:
            process.send_signal(signal.SIGTERM)
        exit_codes = {
            s: p.wait(timeout=10)
            for s, p in zip(SERVICES, processes, strict=True)
        }
        # uvicorn ends itself with the same signal once it has shut down
        # cleanly.
        assert exit_codes["worker"] == 0
        assert {exit_codes["api"], exit_codes["mock_models"]} <= {
            0,
            -signal.SIGTERM,
        }
    finally:
        for process in processes:
            process.kill()
            process.wait()


@pytest.fixture
async def client(api_url: str) -> AsyncIterator[PipelineClient]:
    async with PipelineClient(api_url) as client:
        yield client


async def read_all(client: PipelineClient, job_id: str) -> list[StreamEvent]:
    return [event async for event in client.events(job_id)]


def in_page_order(events: list[StreamEvent]) -> list[dict[str, Any]]:
    """Page results, put in order the way a client does it."""
    assembler = PageAssembler()
    return [
        page["result"]
        for event in events
        if event.type is EventType.PAGE_COMPLETED
        for page in assembler.add(event.data)
    ]


async def test_pdf_job_streams_every_page_and_scores_well(
    client: PipelineClient, tmp_path: Path
) -> None:
    spec = DocSpec(seed=1, pages=10)
    write_pdf(spec, tmp_path / spec.file_name)
    job_id = await client.submit([tmp_path / spec.file_name])
    events = await read_all(client, job_id)

    assert [event.type for event in events] == [
        EventType.STREAM_STARTED,
        *[EventType.PAGE_COMPLETED] * 10,
        EventType.JOB_COMPLETED,
    ]
    assert events[0].data["total_pages"] == 10
    assert [event.seq for event in events[1:]] == list(range(1, 12))
    assert events[-1].data["done"] == 10

    pages = in_page_order(events)
    assert [page["page_num"] for page in pages] == list(range(1, 11))
    assert {page["status"] for page in pages} == {"done"}
    status = await client.job(job_id)
    assert (status["state"], status["done"], status["total_pages"]) == (
        "completed",
        10,
        10,
    )

    truth = truth_document(spec).model_dump(mode="json")
    scores = (await client.evaluate({"pages": pages}, truth))["document"]
    assert 0 < scores["cer"] < 0.05  # the mock makes a few mistakes on purpose
    assert scores["wer"] < 0.15
    assert 0.7 < scores["iou"]["mean"] < 1
    assert 0.9 < scores["ted"]["score"] < 1
    assert scores["ted"]["exact"]
    # Without the second half of the pages, the score must be clearly worse.
    half = (await client.evaluate({"pages": pages[:5]}, truth))["document"]
    assert half["cer"] > 0.3
    assert half["ted"]["score"] < 0.8


async def test_image_set_becomes_one_job_in_upload_order(
    client: PipelineClient, tmp_path: Path
) -> None:
    spec = DocSpec(seed=2, pages=4)
    images = write_images(spec, tmp_path)
    events = await read_all(client, await client.submit(images))
    pages = in_page_order(events)
    assert [page["page_num"] for page in pages] == [1, 2, 3, 4]

    truth = truth_document(spec).model_dump(mode="json")
    answer = await client.evaluate({"pages": pages}, truth)
    # Every page must match its own truth, so no two pages were swapped.
    assert all(page["cer"] < 0.1 for page in answer["pages"])


async def test_broken_pdf_ends_with_job_failed(
    client: PipelineClient, tmp_path: Path
) -> None:
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.7\nthis is not a PDF")
    job_id = await client.submit([broken])
    [event] = await read_all(client, job_id)
    assert event.type is EventType.JOB_FAILED
    assert event.data["error"] == "broken.pdf: The PDF is damaged."
    assert (await client.job(job_id))["state"] == "failed"


async def test_services_report_their_metrics(api_url: str) -> None:
    async with (
        aiohttp.ClientSession() as http,
        http.get(f"{api_url}/metrics") as response,
    ):
        text = await response.text()
    assert 'ocr_uploads_total{outcome="accepted"}' in text
    assert 'ocr_rss_peak_bytes{service="api"}' in text
