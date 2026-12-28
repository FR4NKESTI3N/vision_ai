"""Memory test with large files, in three parts:

1. A 10-page and a 100-page scan (10 and 100 MB) should need about the same
   memory.
2. 50 uploads of 20 MB at the same moment must not get the api killed. Unwritten
   file data and network buffers count towards its limit too, and only show up
   with large uploads.
3. /evaluate requests just under 10 MB, made to need as much memory as possible
   once parsed, must be refused and not get the api killed. A large normal
   request must still be scored.

Restarts the api and the worker before each step, because their peak counts from
the start. The stack must be running, and nothing else should be using it:

    docker compose up --build -d --wait
    uv run --extra tools python scripts/memory_test.py
"""

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

import aiohttp

from common import (
    MB,
    argument_parser,
    compose,
    make_pdfs,
    print_check,
    read_metrics,
    run,
)
from ocr_pipeline.client import PipelineClient
from ocr_pipeline.schemas import EventType
from ocr_pipeline.testdocs.truth import DocSpec

SERVICES = ("api", "worker")
# The slots hold up to 50 images (20 layout, 30 VLM), which 10 pages cannot
# fill. Each is under 1 MB, so this much growth is by design. Keeping the file
# in memory would add 90 MB.
MAX_GROWTH_MB = 50
UPLOADS = 50
UPLOAD_MB = 20
EVALUATE_BYTES = 9_500_000


async def peak_memory(
    args: argparse.Namespace, spec: DocSpec
) -> dict[str, float] | None:
    """Peak of each service in MB for one job, or None if the job or a service
    failed."""
    [pdf] = await asyncio.to_thread(make_pdfs, [spec], args.docs)
    await asyncio.to_thread(compose, "restart", *SERVICES)
    await asyncio.to_thread(compose, "up", "-d", "--wait")
    urls = dict(zip(SERVICES, (args.api, args.worker), strict=True))

    async with (
        aiohttp.ClientSession() as http,
        PipelineClient(args.api) as client,
    ):
        idle = {
            name: await read_metrics(http, url) for name, url in urls.items()
        }
        job_id = await client.submit([pdf])
        async for event in client.events(job_id):
            last = event
        after = {
            name: await read_metrics(http, url) for name, url in urls.items()
        }

    size = pdf.stat().st_size / MB
    peaks = {name: after[name]["ocr_rss_peak_bytes"] / MB for name in urls}
    print(
        f"  {spec.pages:>5}{size:>9.0f} MB"
        + "".join(
            f"{idle[name]['ocr_rss_bytes'] / MB:>10.0f}{peaks[name]:>8.0f}"
            for name in SERVICES
        )
        + f"{sum(peaks.values()):>10.0f}",
        flush=True,
    )
    restarted = [
        name
        for name in urls
        if idle[name].get("process_start_time_seconds")
        != after[name].get("process_start_time_seconds")
    ]
    if last.type is not EventType.JOB_COMPLETED or restarted:
        print(
            f"  The job ended with {last.type.value}. Restarted on the way: "
            f"{restarted or 'none'}"
        )
        return None
    return peaks


async def uploads_at_once(args: argparse.Namespace) -> bool:
    """The files are random bytes, not real PDFs: their jobs fail at once, only
    uploads count."""
    await asyncio.to_thread(compose, "restart", *SERVICES)
    await asyncio.to_thread(compose, "up", "-d", "--wait")
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "random.pdf"
        file.write_bytes(b"%PDF-" + os.urandom(UPLOAD_MB * MB))
        started = time.monotonic()
        async with (
            aiohttp.ClientSession() as http,
            PipelineClient(args.api) as client,
        ):
            before = await start_time(http, args.api)
            answers = await asyncio.gather(
                *(client.submit([file]) for _ in range(UPLOADS)),
                return_exceptions=True,
            )
            seconds = time.monotonic() - started
            survived, state = await api_survived(http, args.api, before)
    refused = sum(isinstance(answer, BaseException) for answer in answers)
    return print_check(
        not refused and survived,
        f"{UPLOADS} uploads of {UPLOAD_MB} MB at once in {seconds:.1f} s: "
        f"{refused} failed, {state}",
    )


async def start_time(http: aiohttp.ClientSession, url: str) -> float | None:
    return (await read_metrics(http, url)).get("process_start_time_seconds")


async def api_survived(
    http: aiohttp.ClientSession, url: str, started_at: float | None
) -> tuple[bool, str]:
    """False if Linux ended any process of the api because of its memory
    limit."""
    # It may be restarting.
    await asyncio.to_thread(compose, "up", "-d", "--wait")
    restarted = await start_time(http, url) != started_at
    kills = await asyncio.to_thread(
        compose,
        "exec",
        "-T",
        "api",
        "grep",
        "oom_kill ",
        "/sys/fs/cgroup/memory.events",
    )
    state = f"api {'restarted' if restarted else 'not restarted'}, {kills}"
    return not restarted and kills == "oom_kill 0", state


def hostile_requests() -> dict[str, bytes]:
    items = {
        "empty pages": b'{"page_num":1}',
        "key-value pairs": b'{"page_num":1,"key_values":['
        + b'{"key":"","value":""},' * 999
        + b"0]}",
        "arrays": b"[]",
        "numbers": b"0",
    }
    return {
        name: b'{"ground_truth":{"pages":[]},"output":{"pages":['
        + b",".join([item] * (EVALUATE_BYTES // (len(item) + 1)))
        + b"]}}"
        for name, item in items.items()
    }


def normal_request() -> bytes:
    """100 pages with 40 blocks each, so 8,000 blocks for both sides."""
    text = "word " * 200
    blocks = [
        {
            "block_id": f"b{n}",
            "layout_tag": "paragraph",
            "reading_order": n,
            "text": text,
        }
        for n in range(1, 41)
    ]
    document = {
        "pages": [
            {"page_num": page, "blocks": blocks} for page in range(1, 101)
        ]
    }
    return json.dumps({"output": document, "ground_truth": document}).encode()


async def large_evaluations(args: argparse.Namespace) -> bool:
    async with aiohttp.ClientSession() as http:

        async def status_of(body: bytes) -> int:
            async with http.post(f"{args.api}/evaluate", data=body) as response:
                await response.read()
                return response.status

        started_at = await start_time(http, args.api)
        normal = normal_request()
        hostile = {
            name: await status_of(body)
            for name, body in hostile_requests().items()
        }
        scored = await status_of(normal) == 200
        survived, state = await api_survived(http, args.api, started_at)
    refused = all(status in (422, 500) for status in hostile.values())
    answers = ", ".join(f"{name} {status}" for name, status in hostile.items())
    return print_check(
        refused and scored and survived,
        f"/evaluate: {answers}. {len(normal) / MB:.1f} MB of normal pages "
        f"after that: {'scored' if scored else 'NOT scored'}, {state}",
    )


async def memory_test(args: argparse.Namespace) -> bool:
    print(f"  {'':>17}{'api, MB':>18}{'worker, MB':>18}{'both, MB':>10}")
    print(
        f"  {'pages':>5}{'file':>12}{'idle':>10}{'peak':>8}{'idle':>10}"
        f"{'peak':>8}{'peaks':>10}"
    )
    small = await peak_memory(args, DocSpec(1, 10, heavy=True))
    large = await peak_memory(args, DocSpec(1, 100, heavy=True))
    if small is None or large is None:
        return print_check(False, "A job or a service failed, see above")
    growth = sum(large.values()) - sum(small.values())
    small_growth = print_check(
        growth < MAX_GROWTH_MB,
        f"Ten times the pages needed {growth:.0f} MB more memory, limit "
        f"{MAX_GROWTH_MB} MB",
    )
    uploads = await uploads_at_once(args)
    evaluations = await large_evaluations(args)
    return small_growth and uploads and evaluations


def main() -> None:
    run(memory_test(argument_parser(__doc__).parse_args()))


if __name__ == "__main__":
    main()
