"""Crash test: SIGKILL the worker container in the middle of a job and check
what is done again.

The stack must be running, and nothing else should be using it:

    docker compose up --build -d --wait
    uv run --extra tools python scripts/crash_test.py
"""

import argparse
import asyncio
import time
from collections import Counter
from typing import Any

import aiohttp

from common import Mock, argument_parser, compose, make_pdfs, print_check, run
from ocr_pipeline.client import PipelineClient, StreamEvent
from ocr_pipeline.schemas import EventType
from ocr_pipeline.testdocs.truth import DocSpec

NO_FAILURES = {"layout": {"failure_rate": 0.0}, "vlm": {"failure_rate": 0.0}}
MAX_RUN_S = 180

type Counts = dict[int, dict[str, int]]  # page number -> counts of the mock


def page_counts(stats: dict[str, Any], model: str) -> Counts:
    return {int(page): counts for page, counts in stats[model]["pages"].items()}


def calls(counts: Counts, page: int) -> int:
    """Calls that the model accepted. A 429 is refused before any work."""
    page_count = counts.get(page, {"requests": 0, "rate_limited": 0})
    return page_count["requests"] - page_count["rate_limited"]


def pages_with(counts: Counts, pages: range, number: int) -> set[int]:
    return {page for page in pages if calls(counts, page) == number}


class StreamReader:
    """The client: reads the job's stream from start to end, across the
    crash."""

    def __init__(self, client: PipelineClient, job_id: str) -> None:
        self._client = client
        self._job_id = job_id
        self.events: list[StreamEvent] = []
        self._new_event = asyncio.Condition()

    @property
    def pages(self) -> list[int]:
        """In order of arrival."""
        return [
            e.data["page_num"]
            for e in self.events
            if e.type is EventType.PAGE_COMPLETED
        ]

    async def read(self) -> None:
        async for event in self._client.events(self._job_id):
            async with self._new_event:
                self.events.append(event)
                self._new_event.notify_all()

    async def wait_for_pages(self, count: int) -> None:
        async with self._new_event:
            await self._new_event.wait_for(lambda: len(self.pages) >= count)


async def crash_test(args: argparse.Namespace) -> bool:
    spec = DocSpec(args.seed, args.pages)
    [pdf] = await asyncio.to_thread(make_pdfs, [spec], args.docs)
    pages = range(1, args.pages + 1)

    async with (
        aiohttp.ClientSession() as http,
        PipelineClient(args.api) as client,
        asyncio.timeout(MAX_RUN_S),
        # Every repeated call must be explained by the crash, so the mock never
        # fails by itself.
        Mock(http, args.mock).changed(NO_FAILURES),
    ):
        mock = Mock(http, args.mock)
        job_id = await client.submit([pdf])
        reader = StreamReader(client, job_id)
        reading = asyncio.create_task(reader.read())
        await reader.wait_for_pages(args.pages // 2)

        await asyncio.to_thread(
            compose, "kill", "--signal", "SIGKILL", "worker"
        )
        killed_at = time.monotonic()
        try:
            # The worker is dead, so nothing changes any more: this is the state
            # it left behind.
            exit_code = await asyncio.to_thread(
                compose, "ps", "--all", "--format", "{{.ExitCode}}", "worker"
            )
            await asyncio.sleep(0.5)  # the client gets the last events
            final_before = set(reader.pages)
            status_before = await client.job(job_id)
            stats_before = await mock.stats(job_id)
        finally:
            await asyncio.to_thread(compose, "start", "worker")
        down_s = time.monotonic() - killed_at

        await reading
        status = await client.job(job_id)
        stats = await mock.stats(job_id)
        replay = [event async for event in client.events(job_id)]

    vlm_before, vlm = (
        page_counts(stats_before, "vlm"),
        page_counts(stats, "vlm"),
    )
    layout_before, layout = (
        page_counts(stats_before, "layout"),
        page_counts(stats, "layout"),
    )
    called = {page for page in pages if calls(vlm_before, page) > 0}
    in_progress = called - final_before
    repeated = {
        page for page in pages if calls(vlm, page) > calls(vlm_before, page) > 0
    }
    # Layout calls that were in progress, or whose answer was not saved yet: no
    # VLM call followed.
    layout_open = {
        page for page in pages if calls(layout_before, page) > 0
    } - called
    layout_repeated = {
        page
        for page in pages
        if calls(layout, page) > calls(layout_before, page) > 0
    }

    print(
        f"\nJob of {args.pages} pages, worker killed with exit code "
        f"{exit_code}, ",
        end="",
    )
    print(f"down for {down_s:.1f} s")
    print(
        f"At the kill: {len(final_before)} pages final, {len(in_progress)} "
        f"with a VLM call in progress, {args.pages - len(called)} not sent to "
        "the VLM yet\n"
    )
    seqs = [event.seq for event in reader.events if event.seq is not None]
    states = Counter(
        e.data["status"]
        for e in reader.events
        if e.type is EventType.PAGE_COMPLETED
    )
    work_done = Counter(
        counts["work_done"]
        for model in (vlm, layout)
        for counts in model.values()
    )
    replayed = {page for page, counts in vlm.items() if counts["replayed"] > 0}
    results = [
        print_check(
            exit_code == "137"
            and len(in_progress) > 0
            and 0 < len(final_before) < args.pages,
            f"The test was valid: SIGKILL (137) with {len(in_progress)} VLM "
            "calls in progress",
        ),
        print_check(
            status["state"] == "completed" and states.total() == args.pages,
            f"Every page is final: job {status['state']}, {dict(states)}",
        ),
        print_check(
            sorted(reader.pages) == list(pages),
            f"The client got every page exactly once: {len(reader.pages)} "
            f"page events, {len(set(reader.pages))} different pages",
        ),
        print_check(
            seqs == list(range(1, args.pages + 2)),
            f"Event numbers have no gaps or repeats: {seqs[0]} to {seqs[-1]}",
        ),
        print_check(
            [(e.seq, e.data) for e in replay if e.seq]
            == [(e.seq, e.data) for e in reader.events if e.seq],
            "A new client that reads the stream from the start gets the same "
            "events",
        ),
        print_check(
            status_before["last_seq"] == len(final_before)
            and not final_before & repeated,
            "Finished pages were not called again: 0 new calls for "
            f"{len(final_before)} pages"
            if not final_before & repeated
            else "Finished pages that were called again: "
            f"{sorted(final_before & repeated)}",
        ),
        print_check(
            repeated == in_progress
            and pages_with(vlm, pages, 2) == in_progress,
            "Only VLM calls in progress were sent again, once each: "
            f"{len(repeated)} repeated, {len(in_progress)} were in progress",
        ),
        print_check(
            layout_repeated <= layout_open,
            "Only layout calls in progress were sent again: "
            f"{len(layout_repeated)} repeated, {len(layout_open)} could have "
            "been in progress",
        ),
        print_check(
            replayed == in_progress,
            f"They had the same key: the mock answered {len(replayed)} from "
            "its stored work",
        ),
        print_check(
            set(work_done) == {1} and work_done.total() == 2 * args.pages,
            "The mock did the work once per page and model: "
            f"{work_done.total()} pieces of work for {args.pages} pages and 2 "
            "models",
        ),
    ]
    verdict = (
        "All checks passed." if all(results) else "At least one check failed."
    )
    print(f"\n{verdict}")
    return all(results)


def main() -> None:
    parser = argument_parser(__doc__)
    parser.add_argument(
        "--pages", type=int, default=60, help="pages of the job (60)"
    )
    parser.add_argument(
        "--seed", type=int, default=1000, help="seed of the document (1000)"
    )
    args = parser.parse_args()
    if not 20 <= args.pages <= 100:
        parser.error("--pages must be 20 to 100")
    run(crash_test(args))


if __name__ == "__main__":
    main()
