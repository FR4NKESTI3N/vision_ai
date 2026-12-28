import json
import logging
import pickle
import subprocess
import sys
from typing import Any

import pytest
from evaluation_helpers import block, html_table, page

from ocr_pipeline.evaluation.evaluate import InvalidInput, evaluate_json
from ocr_pipeline.schemas import PageResult


def request(truth: list[PageResult], output: list[PageResult]) -> bytes:
    def document(pages: list[PageResult]) -> dict[str, Any]:
        return {"pages": [p.model_dump(mode="json") for p in pages]}

    return json.dumps(
        {"output": document(output), "ground_truth": document(truth)}
    ).encode()


def score(
    truth: list[PageResult], output: list[PageResult], max_tree_nodes: int = 500
) -> dict[str, Any]:
    result: dict[str, Any] = json.loads(
        evaluate_json(request(truth, output), max_tree_nodes, 1000)
    )
    return result


def sample(number: int = 1) -> PageResult:
    return page(
        block("h", 1, "heading", text="Invoice", bbox=(5, 5, 50, 10)),
        block(
            "t",
            2,
            "table",
            "h",
            html_table([2, 2], text="ab"),
            bbox=(5, 20, 80, 40),
        ),
        number=number,
    )


PERFECT = {
    "cer": 0,
    "wer": 0,
    "iou": {"mean": 1, "precision": 1, "recall": 1},
    "ted": {"distance": 0, "score": 1, "exact": True},
}


def test_perfect_output() -> None:
    result = score([sample(1), sample(2)], [sample(2), sample(1)])
    assert result == {
        "document": PERFECT,
        "pages": [{**PERFECT, "page_num": 1}, {**PERFECT, "page_num": 2}],
    }


def test_status_and_confidence_do_not_matter() -> None:
    low = sample().model_copy(
        update={"status": "degraded", "confidence": "low"}
    )
    assert score([sample()], [low])["document"] == PERFECT


def test_degraded_page_loses_text_and_grid_but_keeps_boxes() -> None:
    blocks = [b.model_copy(update={"text": None}) for b in sample().blocks]
    result = score([sample()], [page(*blocks)])["document"]
    assert (result["cer"], result["wer"], result["iou"]["mean"]) == (1, 1, 1)
    assert result["ted"]["distance"] == 6  # 2 rows and 4 cells


def test_document_score_is_a_ratio_of_sums() -> None:
    def text_page(number: int, text: str) -> PageResult:
        return page(block("a", 1, text=text), number=number)

    result = score(
        [text_page(1, "ab"), text_page(2, "x" * 98)],
        [text_page(1, ""), text_page(2, "x" * 98)],
    )
    assert [p["cer"] for p in result["pages"]] == [1, 0]
    assert result["document"]["cer"] == pytest.approx(0.02)


def test_document_iou_is_a_mean_over_boxes_not_pages() -> None:
    one = page(block("a", 1, bbox=(0, 0, 5, 5)), number=1)
    three = page(
        *(block(f"b{i}", i, bbox=(i * 10, 0, 5, 5)) for i in (1, 2, 3)),
        number=2,
    )
    nothing = page(number=1)
    assert score([one, three], [nothing, three])["document"]["iou"] == {
        "mean": 0.75,
        "precision": 1,
        "recall": 0.75,
    }


def test_page_missing_on_one_side_counts_as_empty() -> None:
    missing = score([sample(1), sample(2)], [sample(1)])
    assert missing == score([sample(1), sample(2)], [sample(1), page(number=2)])
    assert [p["page_num"] for p in missing["pages"]] == [1, 2]
    assert missing["pages"][1]["cer"] == 1
    # Heading, table, 2 rows, 4 cells.
    assert missing["pages"][1]["ted"]["distance"] == 8
    extra = score([sample(1)], [sample(1), sample(2)])
    assert (
        extra["pages"][1]["cer"],
        extra["pages"][1]["iou"]["precision"],
    ) == (1, 0)


def test_no_pages_at_all() -> None:
    assert score([], []) == {"document": PERFECT, "pages": []}


def test_too_many_nodes_gives_an_approximate_score_and_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    large = page(*(block(f"b{i}", i) for i in range(1, 11)), number=2)
    with caplog.at_level(logging.WARNING):
        result = score(
            [sample(1), large], [sample(1), large], max_tree_nodes=10
        )
    assert [p["ted"]["exact"] for p in result["pages"]] == [True, False]
    assert result["document"]["ted"] == {
        "distance": 0,
        "score": 1,
        "exact": False,
    }
    assert [vars(record)["page"] for record in caplog.records] == [2]


def test_same_input_gives_the_same_bytes() -> None:
    body = request([sample(1), sample(2)], [sample(2)])
    assert evaluate_json(body, 500, 1000) == evaluate_json(body, 500, 1000)


BOX = (0.0, 0.0, 5.0, 5.0)

INVALID = {
    "twice the same page": ([page(), page()], "page number is used twice"),
    "twice the same block": (
        [page(block("a", 1), block("a", 2))],
        "'a' is used twice",
    ),
    "unknown parent": ([page(block("a", 1, parent="z"))], "unknown parent 'z'"),
    "own parent": ([page(block("a", 1, parent="a"))], "own ancestor"),
    "circle": (
        [
            page(
                block("x", 1),
                block("a", 2, parent="b"),
                block("b", 3, parent="a"),
            )
        ],
        "own ancestor",
    ),
    "no page size": (
        [page(block("a", 1, bbox=BOX), size=None)],
        "needs an image_width",
    ),
    "zero page size": (
        [page(block("a", 1, bbox=BOX), size=(10, 0))],
        "needs an image_height",
    ),
    "negative width": (
        [page(block("a", 1, bbox=(0, 0, -1, 5)))],
        "bbox of block 'a'",
    ),
    "huge box": (
        [page(block("a", 1, bbox=(0, 1e300, 1, 5)))],
        "bbox of block 'a'",
    ),
    "not a number": (
        [page(block("a", 1, bbox=(float("nan"), 0, 1, 5)))],
        "bbox",
    ),
}


@pytest.mark.parametrize("name", INVALID)
@pytest.mark.parametrize("side", ["output", "ground_truth"])
def test_invalid_documents(name: str, side: str) -> None:
    pages, message = INVALID[name]
    body = json.dumps(
        {"output": {"pages": []}, "ground_truth": {"pages": []}}
        | {side: {"pages": [p.model_dump() for p in pages]}}
    ).encode()
    with pytest.raises(InvalidInput, match=message) as caught:
        evaluate_json(body, 500, 1000)
    assert side in str(caught.value)


@pytest.mark.parametrize(
    "body", [b"", b"{", b"[]", b"{}", b'{"output": {"pages": 1}}', b"\xff"]
)
def test_body_that_does_not_fit_the_format(body: bytes) -> None:
    with pytest.raises(InvalidInput) as caught:
        evaluate_json(body, 500, 1000)
    assert str(caught.value)


def test_too_many_items_are_refused_before_parsing() -> None:
    # 1 page and 2 blocks on each side, and 3 outer objects.
    body = request([sample()], [sample()])
    assert evaluate_json(body, 500, max_items=9)
    with pytest.raises(
        InvalidInput, match="more than 8 pages, blocks and key-value pairs"
    ):
        evaluate_json(body, 500, max_items=8)
    with pytest.raises(InvalidInput, match="more than 8"):
        # Not even valid JSON.
        evaluate_json(b'{ "a": [' + b'{\n "b": 1}, ' * 8, 500, max_items=8)


def test_braces_in_text_are_not_items() -> None:
    latex = page(
        block("f", 1, "formula", text=r'\frac{1}{x_{2}} {"a"} {\"b\"} {}' * 50)
    )
    assert json.loads(
        evaluate_json(request([latex], [latex]), 500, max_items=7)
    )


def test_message_names_the_field_and_stays_short() -> None:
    bad = {"pages": [{"page_num": 0}] * 1000}
    with pytest.raises(InvalidInput) as caught:
        evaluate_json(
            json.dumps({"output": bad, "ground_truth": {"pages": []}}).encode(),
            500,
            100_000,
        )
    assert "output.pages.0.page_num" in str(caught.value)
    assert "and 995 more" in str(caught.value)
    assert len(str(caught.value)) < 1000


def test_error_survives_the_way_back_from_another_process() -> None:
    copy = pickle.loads(pickle.dumps(InvalidInput("page 3: wrong")))
    assert isinstance(copy, InvalidInput)
    assert str(copy) == "page 3: wrong"


def test_import_is_light() -> None:
    code = (
        "import sys, ocr_pipeline.evaluation.evaluate;print([m for m in "
        "('fastapi', 'aiohttp', 'uvicorn', 'pypdfium2') if m in sys.modules])"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
