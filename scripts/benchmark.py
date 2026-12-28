"""Benchmark: upload 50 PDFs of 20 pages at once, read all streams and check the
four targets.

The stack must be running. For a clean memory reading, start it fresh:

    docker compose up --build -d --wait --force-recreate
    uv run --extra tools python scripts/benchmark.py
"""

import argparse
import asyncio
import contextlib
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import aiohttp

from common import (
    MB,
    Mock,
    argument_parser,
    make_pdfs,
    percentile,
    print_check,
    read_metrics,
    run,
)
from ocr_pipeline.client import ApiError, PipelineClient
from ocr_pipeline.schemas import Block, Document, EventType, PageResult
from ocr_pipeline.testdocs.truth import DocSpec, truth_document

# The targets.
MAX_MEMORY_MB = 500
MAX_TREE_MS = 100
MAX_FIRST_EVENT_MS = 200

TREE_NODES = 50
TREE_REQUESTS = 20
SPIKE_STARTS_AT = 0.2  # share of all pages finished


@dataclass(slots=True)
class JobRun:
    """What the client saw of one job. Times are from `time.monotonic()`."""

    upload_started: float = 0
    accepted: float = 0
    first_event: float | None = None
    pages: list[float] = field(default_factory=list)  # when each page arrived
    statuses: Counter[str] = field(default_factory=Counter)
    # Only of jobs we evaluate.
    results: list[dict[str, Any]] = field(default_factory=list)
    problem: str | None = "the stream ended early"


class Progress:
    """Counts finished pages of all jobs and tells the spike when to start."""

    def __init__(self, total: int) -> None:
        self.total = total
        self.done = 0
        self.spike_due = asyncio.Event()

    def page_done(self) -> None:
        self.done += 1
        if self.done >= self.total * SPIKE_STARTS_AT:
            self.spike_due.set()


async def run_job(
    client: PipelineClient, pdf: Path, progress: Progress, keep_results: bool
) -> JobRun:
    job = JobRun(upload_started=time.monotonic())
    try:
        job_id = await client.submit([pdf], wait_if_full=True)
        job.accepted = time.monotonic()
        async for event in client.events(job_id):
            if job.first_event is None:
                job.first_event = event.received_at
            if event.type is EventType.PAGE_COMPLETED:
                job.pages.append(event.received_at)
                job.statuses[event.data["status"]] += 1
                if keep_results:
                    job.results.append(event.data["result"])
                progress.page_done()
            elif event.type is EventType.JOB_COMPLETED:
                job.problem = None
            elif event.type is EventType.JOB_FAILED:
                job.problem = event.data["error"]
    except (ApiError, aiohttp.ClientError, OSError) as error:
        job.problem = repr(error)
    return job


# --- Memory ---


class MemoryWatch:
    """Reads the memory metrics of api and worker while the benchmark runs."""

    def __init__(
        self, http: aiohttp.ClientSession, urls: dict[str, str]
    ) -> None:
        self._http = http
        self._urls = urls
        # Peak since the service started, bytes.
        self.at_start: dict[str, float] = {}
        self.peak: dict[str, float] = {}
        # Both at the same moment, unlike the sum of the two peaks.
        self.highest_sum = 0.0
        self.restarted: set[str] = set()

    async def start(self) -> None:
        await self.read()
        self.at_start = dict(self.peak)

    async def read(self) -> None:
        now = 0.0
        for name, url in self._urls.items():
            metrics = await read_metrics(self._http, url)
            peak = metrics["ocr_rss_peak_bytes"]
            # A peak only falls when the service starts again.
            if peak < self.peak.get(name, 0):
                self.restarted.add(name)
            self.peak[name] = max(peak, self.peak.get(name, 0))
            now += metrics["ocr_rss_bytes"]
        self.highest_sum = max(self.highest_sum, now)

    async def keep_reading(self) -> None:
        while True:
            # It may be restarting.
            with contextlib.suppress(aiohttp.ClientError, KeyError):
                await self.read()
            await asyncio.sleep(0.5)


# --- The 429 spike ---


@dataclass(slots=True)
class Spike:
    limit: int
    seconds: float
    rate_limited: int = 0  # 429s that the mock's VLM sent during the spike

    async def run(self, mock: Mock, progress: Progress) -> None:
        await progress.spike_due.wait()
        print(
            f"Spike: the VLM accepts {self.limit} calls/s for "
            f"{self.seconds:g} s",
            flush=True,
        )
        before = (await mock.stats())["vlm"]["totals"]["rate_limited"]
        async with mock.changed({"vlm": {"rate_limit": self.limit}}):
            await asyncio.sleep(self.seconds)
            after = (await mock.stats())["vlm"]["totals"]["rate_limited"]
            self.rate_limited = after - before
        print("Spike over, the old limit is back", flush=True)


# --- Tree comparison ---


def ordinary_page() -> list[Block]:
    """A title, then sections of a heading with six paragraphs."""
    blocks = [
        Block(
            block_id="b1",
            layout_tag="title",
            reading_order=1,
            text="Annual report",
        )
    ]
    heading = "b1"
    for number in range(2, TREE_NODES):  # the page itself is a node too
        is_heading = (number - 2) % 7 == 0
        block = Block(
            block_id=f"b{number}",
            layout_tag="heading" if is_heading else "paragraph",
            reading_order=number,
            parent="b1" if is_heading else heading,
            text=f"Block {number} of the page used to time one comparison.",
        )
        if is_heading:
            heading = block.block_id
        blocks.append(block)
    return blocks


def slowest_page() -> list[Block]:
    """The slowest shape we know: each block holds a small block and then all
    the rest."""
    blocks = []
    holder = None
    for number in range(1, TREE_NODES):
        block = Block(
            block_id=f"b{number}",
            layout_tag="paragraph",
            reading_order=number,
            parent=holder,
        )
        if number % 2 == 1:
            holder = block.block_id
        blocks.append(block)
    return blocks


async def time_trees(client: PipelineClient, truth: list[Block]) -> list[float]:
    """Milliseconds of `/evaluate` requests for one page, with HTTP and all
    other metrics."""
    output = [
        block.model_copy(update={"layout_tag": "list"})
        if number % 10 == 5
        else block
        for number, block in enumerate(truth)
    ]
    documents = [
        Document(pages=[PageResult(page_num=1, blocks=blocks)]).model_dump(
            mode="json"
        )
        for blocks in (output, truth)
    ]
    times = []
    for _ in range(TREE_REQUESTS):
        start = time.perf_counter()
        answer = await client.evaluate(*documents)
        times.append((time.perf_counter() - start) * 1000)
        assert answer["document"]["ted"]["exact"]
        assert answer["document"]["ted"]["distance"] > 0
    return times


# --- Report ---


def print_times(name: str, seconds: list[float]) -> None:
    p50, p95, p99 = (percentile(seconds, percent) for percent in (50, 95, 99))
    print(
        f"  {name:<32}{p50:>8.2f}{p95:>8.2f}{p99:>8.2f}"
        f"{max(seconds, default=0):>8.2f}"
    )


async def print_quality(
    client: PipelineClient, specs: list[DocSpec], jobs: list[JobRun]
) -> None:
    print(
        "\nQuality against the known truth (the mock makes mistakes on purpose)"
    )
    print(
        f"  {'document':<24}{'CER':>8}{'WER':>8}{'IoU':>8}{'TED score':>11}"
        f"{'distance':>10}"
    )
    for spec, job in zip(specs, jobs, strict=False):
        truth = truth_document(spec).model_dump(mode="json")
        scores = (await client.evaluate({"pages": job.results}, truth))[
            "document"
        ]
        print(
            f"  {spec.stem:<24}{scores['cer']:>8.4f}{scores['wer']:>8.4f}"
            f"{scores['iou']['mean']:>8.4f}{scores['ted']['score']:>11.4f}"
            f"{scores['ted']['distance']:>10}"
        )


async def benchmark(args: argparse.Namespace) -> bool:
    specs = [DocSpec(seed, args.pages) for seed in range(1, args.jobs + 1)]
    pdfs = await asyncio.to_thread(make_pdfs, specs, args.docs)
    total_pages = args.jobs * args.pages
    progress = Progress(total_pages)
    spike = Spike(args.spike_limit, args.spike_seconds)

    async with (
        aiohttp.ClientSession() as http,
        PipelineClient(args.api) as client,
    ):
        mock = Mock(http, args.mock)
        memory = MemoryWatch(http, {"api": args.api, "worker": args.worker})
        await memory.start()
        calls_before = await mock.stats()

        print(
            f"Uploading {args.jobs} PDFs of {args.pages} pages at once ...",
            flush=True,
        )
        background = [asyncio.create_task(memory.keep_reading())]
        if not args.no_spike:
            background.append(asyncio.create_task(spike.run(mock, progress)))
        start = time.monotonic()
        try:
            jobs = await asyncio.gather(
                *(
                    run_job(
                        client,
                        pdf,
                        progress,
                        keep_results=index < args.evaluate,
                    )
                    for index, pdf in enumerate(pdfs)
                )
            )
        finally:
            for task in background:
                # A spike that is still on puts the old limit back.
                task.cancel()
            ended = await asyncio.gather(*background, return_exceptions=True)
        for result in ended:
            if isinstance(result, Exception):
                raise result
        await memory.read()
        calls = await mock.stats()

        tree_ms = await time_trees(client, ordinary_page())
        slowest_tree_ms = await time_trees(client, slowest_page())

        # --- Print everything ---

        arrivals = [at for job in jobs for at in job.pages]
        statuses = sum((job.statuses for job in jobs), Counter[str]())
        problems = [job.problem for job in jobs if job.problem]
        first_accepted = [
            job.first_event - job.accepted for job in jobs if job.first_event
        ]
        first_upload = [
            job.first_event - job.upload_started
            for job in jobs
            if job.first_event
        ]
        peaks = {name: value / MB for name, value in memory.peak.items()}
        seconds = max(arrivals, default=start) - start

        print("\nTargets")
        ok = print_check(
            sum(peaks.values()) < MAX_MEMORY_MB and not memory.restarted,
            f"Peak memory of api + worker: {sum(peaks.values()):.0f} MB "
            f"(api {peaks['api']:.0f}, worker {peaks['worker']:.0f}), "
            f"target under {MAX_MEMORY_MB} MB",
        )
        if memory.restarted:
            print(
                "        Restarted during the run: "
                f"{', '.join(sorted(memory.restarted))}"
            )
        spike_worked = args.no_spike or spike.rate_limited > 0
        during = (
            "no spike in this run"
            if args.no_spike
            else f"{spike.rate_limited} VLM 429s during the spike"
        )
        ok &= print_check(
            not problems and spike_worked,
            f"Unhandled failed jobs: {len(problems)} of {len(jobs)}, "
            f"{during}, target 0",
        )
        if not spike_worked:
            print(
                "        The spike caused no 429, so it proves nothing. Use "
                "more jobs or pages."
            )
        for problem in sorted(set(problems)):
            print(f"        {problem}")
        ok &= print_check(
            max(tree_ms) < MAX_TREE_MS,
            f"{TREE_NODES}-node tree through /evaluate: slowest "
            f"{max(tree_ms):.1f} ms, median {percentile(tree_ms, 50):.1f} ms, "
            f"target under {MAX_TREE_MS} ms",
        )
        slowest_first = max(first_accepted, default=float("inf")) * 1000
        ok &= print_check(
            len(first_accepted) == len(jobs)
            and slowest_first < MAX_FIRST_EVENT_MS,
            "First stream event after the job was accepted: slowest "
            f"{slowest_first:.0f} ms, median "
            f"{percentile(first_accepted, 50) * 1000:.0f} ms, target under "
            f"{MAX_FIRST_EVENT_MS} ms",
        )

        print("\nThroughput")
        print(
            f"  {len(arrivals)} of {total_pages} pages in {seconds:.1f} s "
            "from the first upload",
            end="",
        )
        print(f" = {len(arrivals) / seconds:.2f} pages/s" if arrivals else "")

        print(
            f"\n{'Latency in seconds':<34}{'p50':>8}{'p95':>8}{'p99':>8}"
            f"{'max':>8}"
        )
        print_times(
            "page, from job accepted",
            [at - job.accepted for job in jobs for at in job.pages],
        )
        print_times(
            "first finished page of a job",
            [min(job.pages) - job.accepted for job in jobs if job.pages],
        )
        print_times("first event, from job accepted", first_accepted)
        print_times("first event, from upload start", first_upload)
        print(
            "  Page latency is mostly waiting for the VLM's rate limit: all "
            "jobs arrive at once."
        )

        print("\nProblems handled on the way")
        for model in ("layout", "vlm"):
            count = Counter(calls[model]["totals"])
            count.subtract(calls_before[model]["totals"])
            print(
                f"  {model:<7} {count['requests']} calls, "
                f"{count['rate_limited']} got a 429, {count['failed']} failed "
                "or never answered"
            )
        print(
            f"  pages   {statuses['done']} done, {statuses['degraded']} "
            f"degraded, {statuses['failed']} failed"
        )

        print(
            "\nMemory (RSS summed over processes, so shared pages count more "
            "than once)"
        )
        print(
            "  highest sum of both at the same moment: "
            f"{memory.highest_sum / MB:.0f} MB"
        )
        at_start = ", ".join(
            f"{k} {v / MB:.0f} MB" for k, v in memory.at_start.items()
        )
        print(f"  peak since the services started, before this run: {at_start}")

        print(
            f"\nSlowest known {TREE_NODES}-node shape: "
            f"slowest {max(slowest_tree_ms):.1f} ms, "
            f"median {percentile(slowest_tree_ms, 50):.1f} ms"
        )
        if args.evaluate:
            await print_quality(client, specs[: args.evaluate], jobs)

    print(
        f"\n{'All targets met.' if ok else 'At least one target was missed.'}"
    )
    return ok


def main() -> None:
    parser = argument_parser(__doc__)
    parser.add_argument(
        "--jobs", type=int, default=50, help="number of PDFs (50)"
    )
    parser.add_argument(
        "--pages", type=int, default=20, help="pages per PDF (20)"
    )
    parser.add_argument(
        "--evaluate", type=int, default=3, help="jobs to compare with truth (3)"
    )
    parser.add_argument(
        "--no-spike", action="store_true", help="do not lower the VLM's limit"
    )
    parser.add_argument(
        "--spike-limit",
        type=int,
        default=4,
        help="VLM calls/s in the spike (4)",
    )
    parser.add_argument(
        "--spike-seconds", type=float, default=15, help="its length (15)"
    )
    args = parser.parse_args()
    if args.jobs < 1 or not 1 <= args.pages <= 100 or args.evaluate < 0:
        parser.error(
            "--jobs must be at least 1, --pages 1 to 100, --evaluate at least 0"
        )
    run(benchmark(args))


if __name__ == "__main__":
    main()
