import asyncio
import contextlib
import io
import json
import logging
import time
from dataclasses import replace
from itertools import pairwise

import aiohttp
import pytest
import uvicorn
from PIL import Image
from rapidfuzz.distance import Levenshtein

from ocr_pipeline.documents.tables import markdown_table_to_html
from ocr_pipeline.mock_models import app as mock_app
from ocr_pipeline.mock_models.answers import (
    MISTAKES,
    NO_MISTAKES,
    layout_answer,
    markdown_table,
    vlm_answer,
)
from ocr_pipeline.mock_models.app import SlidingWindow, create_app
from ocr_pipeline.schemas import LayoutBlock, LayoutResponse, VlmResponse
from ocr_pipeline.telemetry import JsonFormatter, new_trace_id, traceparent
from ocr_pipeline.testdocs.truth import (
    DocSpec,
    table_html,
    table_rows,
    truth_page,
)

NAME = "testdoc-s7-20p.pdf"
SPEC = DocSpec(7, 20)
FAST = {
    "rate_limit": 1000,
    "latency_min_s": 0,
    "latency_max_s": 0.01,
    "failure_rate": 0,
}


def jpeg(width=827, height=1169):
    buffer = io.BytesIO()
    Image.new("L", (width, height), 255).save(buffer, "JPEG")
    return buffer.getvalue()


IMAGE = jpeg()


class Mock:
    def __init__(self, session, url):
        self.session = session
        self.url = url

    def headers(
        self,
        page=1,
        name=NAME,
        job="job",
        key=None,
        file_page=None,
        trace_id=None,
    ):
        headers = {
            "X-Job-Id": job,
            "X-File-Name": name,
            "X-File-Page": str(file_page or page),
            "X-Page-Num": str(page),
        }
        if trace_id:
            headers["traceparent"] = traceparent(trace_id)
        return headers | ({"Idempotency-Key": key} if key else {})

    async def layout(self, image=IMAGE, give_up_after=10, **caller):
        async with self.session.post(
            f"{self.url}/v1/predict/layout",
            data=image,
            headers=self.headers(**caller) | {"Content-Type": "image/jpeg"},
            timeout=aiohttp.ClientTimeout(total=give_up_after),
        ) as response:
            return response.status, await response.read(), response.headers

    async def vlm(self, blocks, image=IMAGE, give_up_after=10, **caller):
        form = aiohttp.FormData()
        form.add_field(
            "image", image, filename="page.jpg", content_type="image/jpeg"
        )
        form.add_field(
            "blocks", blocks if isinstance(blocks, str) else as_json(blocks)
        )
        async with self.session.post(
            f"{self.url}/v1/predict/vlm",
            data=form,
            headers=self.headers(**caller),
            timeout=aiohttp.ClientTimeout(total=give_up_after),
        ) as response:
            return response.status, await response.read(), response.headers

    async def control(self, **change):
        async with self.session.post(
            f"{self.url}/control", json=change
        ) as response:
            return response.status, await response.json()

    async def reset(self):
        async with self.session.post(f"{self.url}/control/reset") as response:
            return await response.json()

    async def stats(self, job="job"):
        async with self.session.get(
            f"{self.url}/stats", params={"job_id": job}
        ) as response:
            return await response.json()


def as_json(blocks):
    return json.dumps([block.model_dump() for block in blocks])


@contextlib.asynccontextmanager
async def serve():
    config = uvicorn.Config(
        create_app(),
        port=0,
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=1,
    )
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 - uvicorn has no event for this
        await asyncio.sleep(0.005)
    port = server.servers[0].sockets[0].getsockname()[1]
    try:
        async with aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=0)
        ) as session:
            yield Mock(session, f"http://127.0.0.1:{port}")
    finally:
        server.should_exit = True
        await task


@pytest.fixture
async def mock():
    async with serve() as mock:
        await mock.control(layout=FAST, vlm=FAST)
        yield mock


# --- Rate limit ---


def test_window_is_strict_and_uses_its_whole_limit():
    now = 0.0
    window = SlidingWindow(clock=lambda: now)
    accepted = []
    for step in range(5000):  # 5 s, one try per ms
        now = step / 1000
        if window.try_accept(10) is None:
            accepted.append(now)
    assert len(accepted) == 50
    assert all(
        later - first >= 1.0
        for first, later in zip(accepted, accepted[10:], strict=False)
    )


def test_window_counts_across_the_clock_second():
    now = 0.9
    window = SlidingWindow(clock=lambda: now)
    assert all(window.try_accept(10) is None for _ in range(10))
    now = 1.1  # a counter per clock second would accept this
    assert window.try_accept(10) == pytest.approx(0.8)
    now = 1.89
    assert window.try_accept(10) is not None
    now = 1.91
    assert window.try_accept(10) is None


def test_lowered_limit_applies_at_once():
    now = 0.0
    window = SlidingWindow(clock=lambda: now)
    for step in range(10):
        now = step / 100
        assert window.try_accept(10) is None
    now = 0.5
    # The last 4 of the 10 must leave until there are fewer than 4: the first of
    # them at 1.06.
    assert window.try_accept(4) == pytest.approx(0.56)
    now = 1.05
    assert window.try_accept(4) is not None
    now = 1.0601
    assert window.try_accept(4) is None
    assert window.try_accept(0) == 1.0


async def test_over_the_limit_is_a_429_with_retry_after(mock):
    await mock.control(layout={"rate_limit": 20})
    replies = await asyncio.gather(
        *(mock.layout(page=1 + n % 20) for n in range(50))
    )
    statuses = [status for status, _, _ in replies]
    assert (statuses.count(200), statuses.count(429)) == (20, 30)
    assert all(
        headers["Retry-After"] == "1"
        for status, _, headers in replies
        if status == 429
    )
    totals = (await mock.stats())["layout"]["totals"]
    assert (totals["requests"], totals["rate_limited"], totals["answered"]) == (
        50,
        30,
        20,
    )
    # The other endpoint has its own limit.
    assert (await mock.vlm([]))[0] == 200
    await asyncio.sleep(1.0)
    assert (await mock.layout())[0] == 200


async def test_limit_holds_for_steady_traffic(mock):
    """Counted on the client: no 1 s window between answers sent has more than
    the limit."""
    await mock.control(
        layout={"rate_limit": 20, "latency_min_s": 0, "latency_max_s": 0}
    )
    start = time.monotonic()
    calls = []
    while time.monotonic() - start < 2.5:
        calls.append(asyncio.create_task(mock.layout()))
        await asyncio.sleep(0.01)
    replies = await asyncio.gather(*calls)
    accepted = sum(status == 200 for status, _, _ in replies)
    # Windows start at 0, 1 and 2 s.
    assert accepted == 60


async def test_rejected_upload_keeps_the_connection_usable(mock):
    await mock.control(layout={"rate_limit": 0})
    opened = []

    async def on_open(*_):
        opened.append(1)

    trace = aiohttp.TraceConfig()
    trace.on_connection_create_end.append(on_open)
    async with aiohttp.ClientSession(trace_configs=[trace]) as session:
        for _ in range(3):
            assert (
                await Mock(session, mock.url).layout(image=b"x" * 5_000_000)
            )[0] == 429
    assert len(opened) == 1


# --- Repeated calls ---


async def test_same_key_gets_the_stored_answer_and_counts_against_the_limit(
    mock,
):
    first = await mock.layout(key="job:1:layout")
    second = await mock.layout(key="job:1:layout")
    assert first[0] == second[0] == 200
    assert first[1] == second[1]
    counts = (await mock.stats())["layout"]["pages"]["1"]
    assert counts == {
        "requests": 2,
        "rate_limited": 0,
        "failed": 0,
        "answered": 2,
        "replayed": 1,
        "work_done": 1,
    }
    await mock.control(layout={"rate_limit": 2})
    assert (await mock.layout(key="job:1:layout"))[0] == 429


async def test_equal_calls_at_the_same_time_share_the_work(mock):
    await mock.control(vlm={"latency_min_s": 0.2, "latency_max_s": 0.2})
    replies = await asyncio.gather(*(mock.vlm([], key="k") for _ in range(5)))
    assert {status for status, _, _ in replies} == {200}
    assert len({body for _, body, _ in replies}) == 1
    counts = (await mock.stats())["vlm"]["totals"]
    assert (counts["work_done"], counts["answered"], counts["replayed"]) == (
        1,
        5,
        4,
    )


async def test_work_goes_on_when_the_caller_disconnects(mock):
    await mock.control(vlm={"latency_min_s": 0.5, "latency_max_s": 0.5})
    with pytest.raises(TimeoutError):
        await mock.vlm([], key="k", give_up_after=0.2)
    start = time.monotonic()
    assert (await mock.vlm([], key="k"))[0] == 200
    # It waited for the rest of the first call only.
    assert time.monotonic() - start < 0.4
    counts = (await mock.stats())["vlm"]["totals"]
    assert counts["requests"] == 2
    assert (counts["work_done"], counts["answered"], counts["replayed"]) == (
        1,
        1,
        1,
    )


async def test_work_is_counted_when_nobody_comes_back(mock):
    await mock.control(vlm={"latency_min_s": 0.3, "latency_max_s": 0.3})
    with pytest.raises(TimeoutError):
        await mock.vlm([], key="k", give_up_after=0.1)
    assert (await mock.stats())["vlm"]["totals"]["work_done"] == 0
    await asyncio.sleep(0.4)
    counts = (await mock.stats())["vlm"]["totals"]
    assert (counts["work_done"], counts["answered"]) == (1, 0)


async def test_calls_without_a_key_are_never_shared(mock):
    await mock.layout()
    await mock.layout()
    assert (await mock.stats())["layout"]["totals"]["work_done"] == 2


async def test_stored_answers_are_bounded(mock, monkeypatch):
    monkeypatch.setattr(mock_app, "MAX_STORED_ANSWERS", 3)
    for number in range(1, 5):
        await mock.layout(page=number, key=f"k{number}")
    await mock.layout(page=4, key="k4")
    await mock.layout(page=2, key="k2")
    assert (await mock.stats())["layout"]["totals"]["replayed"] == 2
    await mock.layout(page=1, key="k1")  # the oldest is gone
    totals = (await mock.stats())["layout"]["totals"]
    assert (totals["replayed"], totals["work_done"]) == (2, 5)


# --- Failures ---


async def test_failures_are_not_stored(mock):
    await mock.control(layout={"failure_rate": 1, "hang_share": 0})
    start = time.monotonic()
    assert (await mock.layout(key="k"))[0] == 500
    assert time.monotonic() - start < 0.5
    await mock.control(layout={"failure_rate": 0})
    assert (await mock.layout(key="k"))[0] == 200
    counts = (await mock.stats())["layout"]["pages"]["1"]
    assert (counts["failed"], counts["answered"], counts["replayed"]) == (
        1,
        1,
        0,
    )


async def test_hanging_call_never_answers_and_does_not_block_a_retry(mock):
    await mock.control(vlm={"failure_rate": 1, "hang_share": 1})
    with pytest.raises(TimeoutError):
        await mock.vlm([], key="k", give_up_after=0.5)
    await mock.control(vlm={"failure_rate": 0})
    assert (await mock.vlm([], key="k", give_up_after=0.5))[0] == 200
    counts = (await mock.stats())["vlm"]["totals"]
    assert (counts["requests"], counts["failed"], counts["work_done"]) == (
        2,
        1,
        1,
    )


async def test_failure_rate_and_reliability(mock):
    await mock.control(layout={"failure_rate": 0.3, "hang_share": 0})
    replies = await asyncio.gather(*(mock.layout() for _ in range(400)))
    failed = sum(status == 500 for status, _, _ in replies)
    # More than 5 standard deviations on each side of 120.
    assert 70 < failed < 170
    await mock.control(layout={"failure_rate": 0})
    replies = await asyncio.gather(*(mock.layout() for _ in range(400)))
    assert {status for status, _, _ in replies} == {200}


async def test_invalid_layout_requests(mock):
    assert (await mock.layout(image=b"not an image"))[0] == 400
    assert (await mock.layout(page=21))[0] == 400  # the file has 20 pages
    assert (await mock.layout(page="one"))[0] == 400
    totals = (await mock.stats())["layout"]["totals"]
    assert (totals["requests"], totals["failed"], totals["work_done"]) == (
        3,
        3,
        0,
    )


async def test_invalid_vlm_requests(mock):
    assert (await mock.vlm("not json"))[0] == 400
    assert (await mock.vlm([], image=b"not an image"))[0] == 400
    async with mock.session.post(
        f"{mock.url}/v1/predict/vlm", data=b"plain"
    ) as response:
        assert response.status == 400


# --- Logs ---


class Lines(logging.Handler):
    """Formats at once, as in production: the log context is gone afterwards."""

    def __init__(self):
        super().__init__()
        self.setFormatter(JsonFormatter("mock-models"))
        self.lines = asyncio.Queue()

    def emit(self, record):
        self.lines.put_nowait(json.loads(self.format(record)))


async def test_each_call_is_logged_with_the_callers_trace_id(mock, monkeypatch):
    handler = Lines()
    logger = logging.Logger("mock", logging.DEBUG)
    logger.addHandler(handler)
    monkeypatch.setattr(mock_app, "logger", logger)

    async def logged(**caller):
        trace_id = new_trace_id()
        with contextlib.suppress(TimeoutError):
            await mock.layout(page=3, trace_id=trace_id, **caller)
        line = await asyncio.wait_for(handler.lines.get(), 2)
        assert line["trace_id"] == trace_id
        assert (line["job_id"], line["page"], line["stage"]) == (
            "job",
            3,
            "layout",
        )
        assert line["duration_s"] >= 0
        return line["outcome"], line["status"], line["level"]

    assert await logged(key="k") == ("answered", 200, "INFO")
    assert await logged(key="k") == ("replayed", 200, "INFO")
    assert await logged(image=b"not an image") == ("failed", 400, "INFO")
    await mock.control(layout={"latency_min_s": 1, "latency_max_s": 1})
    assert await logged(give_up_after=0.2) == ("caller_left", 499, "INFO")
    await mock.control(layout={"failure_rate": 1, "hang_share": 0})
    assert await logged() == ("failed", 500, "INFO")
    await mock.control(layout={"hang_share": 1})
    assert await logged(give_up_after=0.2) == ("failed", 499, "INFO")
    await mock.control(layout={"rate_limit": 0})
    assert await logged() == ("rate_limited", 429, "DEBUG")
    assert handler.lines.empty()


# --- Control and stats ---


async def test_default_settings():
    async with serve() as mock:
        settings = await mock.reset()
        assert settings["layout"] == {
            "rate_limit": 100,
            "latency_min_s": 0.045,
            "latency_max_s": 0.055,
            "failure_rate": 0.02,
            "hang_share": 0.2,
        }
        assert settings["vlm"] == {
            "rate_limit": 10,
            "latency_min_s": 1.5,
            "latency_max_s": 3.0,
            "failure_rate": 0.05,
            "hang_share": 0.2,
        }


async def test_latency_is_as_configured(mock):
    await mock.control(layout={"latency_min_s": 0.2, "latency_max_s": 0.25})
    start = time.monotonic()
    await mock.layout()
    assert 0.2 <= time.monotonic() - start < 0.4


async def test_control_changes_only_the_given_fields(mock):
    status, settings = await mock.control(vlm={"rate_limit": 4})
    assert status == 200
    assert settings["vlm"] == FAST | {"rate_limit": 4, "hang_share": 0.2}
    assert settings["layout"] == FAST | {"hang_share": 0.2}


@pytest.mark.parametrize(
    "change",
    [
        {"vlm": {"rate": 4}},
        {"vlm": {"failure_rate": 1.5}},
        {"vlm": {"latency_min_s": 5}},
        {"layout": {"rate_limit": 1}, "vlm": {"rate_limit": -1}},
        {"vml": {}},
    ],
)
async def test_invalid_control_changes_nothing(mock, change):
    before = (await mock.control())[1]
    assert (await mock.control(**change))[0] == 422
    assert (await mock.control())[1] == before


async def test_stats_are_per_job_and_page_and_reset_clears_them(mock):
    await mock.layout(page=1, job="a")
    await mock.layout(page=2, job="a")
    await mock.layout(page=2, job="a")
    await mock.layout(page=1, job="b")
    # The page in the job can differ from the page in the file.
    await mock.layout(page=9, file_page=1, job="b")
    stats = (await mock.stats("a"))["layout"]
    assert {
        page: counts["requests"] for page, counts in stats["pages"].items()
    } == {"1": 1, "2": 2}
    assert stats["totals"]["requests"] == 5
    assert set((await mock.stats("b"))["layout"]["pages"]) == {"1", "9"}
    await mock.reset()
    stats = await mock.stats("a")
    assert stats["layout"]["pages"] == {}
    assert set(stats["layout"]["totals"].values()) == {0}


# --- Answers ---


async def test_known_file_over_http(mock):
    status, body, _ = await mock.layout(page=2)
    layout = LayoutResponse.model_validate_json(body)
    assert status == 200
    assert layout == layout_answer(truth_page(SPEC, 2), NAME, 2)
    prefixed = [
        b.model_copy(update={"block_id": f"p2-{b.block_id}"})
        for b in layout.blocks
    ]
    status, body, _ = await mock.vlm(prefixed, page=2)
    vlm = VlmResponse.model_validate_json(body)
    assert status == 200
    assert [block.block_id for block in vlm.blocks] == [
        block.block_id for block in prefixed
    ]


async def test_unknown_file_gets_made_up_answers(mock):
    name = "%E0%A4%B0%E0%A4%BF%20report.pdf"
    _, body, _ = await mock.layout(image=jpeg(400, 300), name=name)
    layout = LayoutResponse.model_validate_json(body)
    assert len(layout.blocks) > 3
    for block in layout.blocks:
        x, y, width, height = block.bbox
        assert x > 0 and y > 0 and x + width <= 400 and y + height <= 300
    _, body, _ = await mock.vlm(layout.blocks, name=name)
    vlm = VlmResponse.model_validate_json(body)
    assert [b.block_id for b in vlm.blocks] == [
        b.block_id for b in layout.blocks
    ]
    assert all("from the mock model" in block.text for block in vlm.blocks)


def all_pages():
    for seed in range(20):
        spec = DocSpec(seed, 20)
        for page in range(1, 21):
            yield spec.file_name, page, truth_page(spec, page)


def plain(text):
    """Table cells or text, for comparing characters."""
    if text.startswith("<table>"):
        return " ".join(cell for row in table_rows(text) for cell in row)
    return text


def html_or_text(text):
    return plain(markdown_table_to_html(text) or text)


def test_without_mistakes_the_answers_are_the_truth():
    for name, page, truth in all_pages():
        layout = layout_answer(truth, name, page, NO_MISTAKES)
        assert [b.bbox for b in layout.blocks] == [b.bbox for b in truth.blocks]
        assert [b.layout_tag for b in layout.blocks] == [
            b.layout_tag for b in truth.blocks
        ]
        vlm = vlm_answer(truth, layout.blocks, name, page, NO_MISTAKES)
        assert vlm.extra_blocks == []
        assert vlm.key_values == truth.key_values
        for answer, block in zip(vlm.blocks, truth.blocks, strict=True):
            is_table = block.layout_tag == "table"
            expected = (
                markdown_table(table_rows(block.text))
                if is_table
                else block.text
            )
            assert answer.text == expected


def test_our_markdown_becomes_the_truths_html():
    rows = [["Item", "p < 0.05"], ["A|B & C", "1"], ["short row"]]
    assert markdown_table(rows).split("\n")[2] == r"| A\|B & C | 1 |"
    assert markdown_table_to_html(markdown_table(rows)) == table_html(rows)


def test_answers_are_repeatable():
    for name, page, truth in list(all_pages())[:20]:
        layout = layout_answer(truth, name, page)
        assert layout == layout_answer(truth, name, page)
        first = vlm_answer(truth, layout.blocks, name, page)
        assert first == vlm_answer(truth, layout.blocks, name, page)


def test_layout_makes_mistakes_at_the_set_rates():
    blocks = missed = wrong = extra = pages = 0
    for name, page, truth in all_pages():
        answer = layout_answer(truth, name, page)
        pages += 1
        blocks += len(truth.blocks)
        found = [
            block for block in answer.blocks if block.layout_tag != "figure"
        ]
        extra += len(answer.blocks) - len(found)
        missed += len(truth.blocks) - len(found)
        by_top = {block.bbox[1]: block for block in truth.blocks}
        for block in found:
            nearest = by_top[
                min(by_top, key=lambda top: abs(top - block.bbox[1]))
            ]
            wrong += nearest.layout_tag != block.layout_tag
            shifts = [
                abs(a - b)
                for a, b in zip(nearest.bbox, block.bbox, strict=True)
            ]
            assert max(shifts) <= 2 * MISTAKES.box_shift_px + 0.11
        assert [b.reading_order for b in answer.blocks] == list(
            range(1, len(answer.blocks) + 1)
        )
        tops = [block.bbox[1] for block in answer.blocks]
        assert all(b - a > -5 for a, b in pairwise(tops))
    assert missed / blocks == pytest.approx(MISTAKES.missed_block_rate, rel=0.3)
    assert wrong / blocks == pytest.approx(MISTAKES.wrong_type_rate, rel=0.3)
    assert extra / pages == pytest.approx(MISTAKES.extra_block_rate, rel=0.4)


def test_character_errors_are_close_to_the_set_rate_and_never_above():
    """Only wrong characters, so every edit can be explained."""
    only_characters = replace(NO_MISTAKES, wrong_character_rate=0.05)
    edits = swapped = letters = characters = 0
    for name, page, truth in all_pages():
        layout = layout_answer(truth, name, page, NO_MISTAKES)
        answer = vlm_answer(truth, layout.blocks, name, page, only_characters)
        for block, read in zip(truth.blocks, answer.blocks, strict=True):
            true, got = plain(block.text), html_or_text(read.text)
            assert len(true) == len(got)
            distance = Levenshtein.distance(true, got)
            different = sum(a != b for a, b in zip(true, got, strict=True))
            assert distance <= different
            edits += distance
            swapped += different
            letters += sum(character.isalnum() for character in true)
            characters += len(true)
    assert swapped / letters == pytest.approx(0.05, rel=0.05)
    assert edits / swapped > 0.98
    assert 0.03 < edits / characters <= 0.05


def test_missing_cells_and_rows():
    broken = replace(NO_MISTAKES, dropped_cell_rate=1, dropped_row_rate=1)
    checked = 0
    for name, page, truth in list(all_pages())[:20]:
        layout = layout_answer(truth, name, page, NO_MISTAKES)
        answer = vlm_answer(truth, layout.blocks, name, page, broken)
        for block, read in zip(truth.blocks, answer.blocks, strict=True):
            if block.layout_tag != "table":
                continue
            rows = table_rows(block.text)
            lines = read.text.split("\n")
            # One row less, one separator line more.
            assert len(lines) == len(rows)
            checked += 1
    assert checked >= 8


def test_vlm_answers_by_position_for_the_blocks_it_was_given():
    truth = truth_page(SPEC, 5)
    given = layout_answer(truth, NAME, 5, NO_MISTAKES).blocks
    left_out = [given.pop(4), given.pop(3)]  # two in a row, missed by layout
    first = given.pop(0)
    stain = LayoutBlock(
        block_id="stain",
        layout_tag="figure",
        bbox=(780, 300, 30, 40),
        reading_order=99,
    )
    renamed = [
        b.model_copy(update={"block_id": f"p5-{b.block_id}"}) for b in given
    ][::-1]
    answer = vlm_answer(truth, [*renamed, stain], NAME, 5, NO_MISTAKES)
    texts = {block.block_id: block.text for block in answer.blocks}
    by_box = {block.bbox: block.text for block in truth.blocks}
    assert texts.pop("stain") == ""
    assert set(texts) == {block.block_id for block in renamed}
    for block in renamed:
        if block.layout_tag != "table":
            assert texts[block.block_id] == by_box[block.bbox]
    # In reading order, each after the given block before it.
    assert [extra.after for extra in answer.extra_blocks] == [
        None,
        "p5-b3",
        "p5-b3",
    ]
    assert [extra.layout_tag for extra in answer.extra_blocks] == [
        first.layout_tag,
        left_out[1].layout_tag,
        left_out[0].layout_tag,
    ]


def test_table_read_as_a_paragraph_is_plain_text():
    truth = next(
        t
        for _, _, t in all_pages()
        if any(b.layout_tag == "table" for b in t.blocks)
    )
    given = layout_answer(truth, "x", 1, NO_MISTAKES).blocks
    index = next(
        i for i, block in enumerate(given) if block.layout_tag == "table"
    )
    given[index] = given[index].model_copy(update={"layout_tag": "paragraph"})
    text = vlm_answer(truth, given, "x", 1, NO_MISTAKES).blocks[index].text
    assert " ".join(text.split()) == plain(truth.blocks[index].text)
