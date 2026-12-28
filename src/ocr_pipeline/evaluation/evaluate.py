"""Scores an output document against its ground truth: the work behind POST
/evaluate.

Runs in a separate process, so it only takes and returns bytes, and imports
little.
"""

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ocr_pipeline.evaluation.iou import BoxCount, compare_boxes
from ocr_pipeline.evaluation.ted import TreeDiff, compare_trees, page_tree
from ocr_pipeline.evaluation.text import (
    EditCount,
    character_errors,
    text_stream,
    word_errors,
)
from ocr_pipeline.schemas import (
    Block,
    Document,
    EvaluateRequest,
    EvaluateResponse,
    IouScore,
    PageResult,
    PageScores,
    Scores,
    TedScore,
)

logger = logging.getLogger(__name__)

# Largest page side and box coordinate; keeps the arithmetic finite.
_MAX_PIXELS = 1_000_000
_ERRORS_SHOWN = 5
# Every page, block and key-value pair is a JSON object with at least one key.
# Inside a string the quote would be escaped, so text with braces, such as
# LaTeX, does not count.
_JSON_OBJECT = re.compile(rb'\{\s*"')


class InvalidInput(ValueError):
    """The request cannot be scored. The message is safe to show the client."""


@dataclass(frozen=True, slots=True)
class _Counts:
    """Sums for one page or a whole document. Rates and scores are computed from
    these."""

    characters: EditCount = field(default_factory=EditCount)
    words: EditCount = field(default_factory=EditCount)
    boxes: BoxCount = field(default_factory=BoxCount)
    trees: TreeDiff = field(default_factory=TreeDiff)

    def __add__(self, other: "_Counts") -> "_Counts":
        return _Counts(
            self.characters + other.characters,
            self.words + other.words,
            self.boxes + other.boxes,
            self.trees + other.trees,
        )

    def scores(self) -> dict[str, Any]:
        boxes, trees = self.boxes, self.trees
        return {
            "cer": self.characters.rate,
            "wer": self.words.rate,
            "iou": IouScore(
                mean=boxes.mean, precision=boxes.precision, recall=boxes.recall
            ),
            "ted": TedScore(
                distance=trees.distance, score=trees.score, exact=trees.exact
            ),
        }


def evaluate_json(body: bytes, max_tree_nodes: int, max_items: int) -> bytes:
    """EvaluateRequest JSON in, EvaluateResponse JSON out. Raises
    InvalidInput."""
    # Before parsing: a parsed object can need 100 times the memory of its JSON.
    if sum(1 for _ in _JSON_OBJECT.finditer(body)) > max_items:
        raise InvalidInput(
            f"The documents have more than {max_items} pages, blocks and "
            "key-value pairs together."
        )
    try:
        request = EvaluateRequest.model_validate_json(body)
    except ValidationError as error:
        raise InvalidInput(_describe(error)) from None
    return evaluate(request, max_tree_nodes).model_dump_json().encode()


def evaluate(request: EvaluateRequest, max_tree_nodes: int) -> EvaluateResponse:
    """Pages are matched by number. A page missing on one side counts as
    empty."""
    truth = _pages_by_number("ground_truth", request.ground_truth)
    predicted = _pages_by_number("output", request.output)
    counts = {
        number: _compare_pages(
            truth.get(number) or PageResult(page_num=number),
            predicted.get(number) or PageResult(page_num=number),
            max_tree_nodes,
        )
        for number in sorted(truth.keys() | predicted.keys())
    }
    return EvaluateResponse(
        document=Scores(**sum(counts.values(), _Counts()).scores()),
        pages=[
            PageScores(page_num=number, **page.scores())
            for number, page in counts.items()
        ],
    )


def _compare_pages(
    truth: PageResult, predicted: PageResult, max_tree_nodes: int
) -> _Counts:
    true_text, predicted_text = (
        text_stream(truth.blocks),
        text_stream(predicted.blocks),
    )
    trees = compare_trees(
        page_tree(truth.blocks), page_tree(predicted.blocks), max_tree_nodes
    )
    if not trees.exact:
        logger.warning(
            "page has too many blocks for the exact tree edit distance",
            extra={"page": truth.page_num, "max_tree_nodes": max_tree_nodes},
        )
    return _Counts(
        characters=character_errors(true_text, predicted_text),
        words=word_errors(true_text, predicted_text),
        boxes=compare_boxes(truth, predicted),
        trees=trees,
    )


# --- Checks that the data model cannot express ---


def _pages_by_number(side: str, document: Document) -> dict[int, PageResult]:
    pages: dict[int, PageResult] = {}
    for page in document.pages:
        where = f"{side}, page {page.page_num}"
        if page.page_num in pages:
            raise InvalidInput(f"{where}: the page number is used twice")
        _check_blocks(where, page.blocks)
        _check_boxes(where, page)
        pages[page.page_num] = page
    return pages


def _check_blocks(where: str, blocks: Iterable[Block]) -> None:
    """Block IDs are unique, and following the parents always ends at a block
    without one."""
    parents: dict[str, str | None] = {}
    for block in blocks:
        if block.block_id in parents:
            raise InvalidInput(
                f"{where}: block ID {_quote(block.block_id)} is used twice"
            )
        parents[block.block_id] = block.parent

    checked: set[str | None] = {None}
    for block_id in parents:
        path: set[str | None] = set()
        current: str | None = block_id
        while current is not None and current not in checked:
            if current in path:
                raise InvalidInput(
                    f"{where}: block {_quote(current)} is its own ancestor"
                )
            path.add(current)
            parent = parents[current]
            if parent is not None and parent not in parents:
                raise InvalidInput(
                    f"{where}: block {_quote(current)} has an unknown parent "
                    f"{_quote(parent)}"
                )
            current = parent
        checked |= path


def _check_boxes(where: str, page: PageResult) -> None:
    boxes = [
        (block.block_id, block.bbox)
        for block in page.blocks
        if block.bbox is not None
    ]
    if not boxes:
        return
    for name, size in (
        ("image_width", page.image_width),
        ("image_height", page.image_height),
    ):
        if size is None or not 1 <= size <= _MAX_PIXELS:
            raise InvalidInput(
                f"{where}: a page with boxes needs an {name} from 1 to "
                f"{_MAX_PIXELS}"
            )
    for block_id, (x, y, width, height) in boxes:
        # Written so that NaN fails too.
        if not (
            abs(x) <= _MAX_PIXELS
            and abs(y) <= _MAX_PIXELS
            and 0 <= width <= _MAX_PIXELS
            and 0 <= height <= _MAX_PIXELS
        ):
            raise InvalidInput(
                f"{where}: the bbox of block {_quote(block_id)} is negative "
                "in size or out of range"
            )


def _quote(value: str) -> str:
    return repr(value[:60])


def _describe(error: ValidationError) -> str:
    errors = error.errors(
        include_url=False, include_context=False, include_input=False
    )
    shown = [
        f"{'.'.join(map(str, item['loc'])) or 'body'}: {item['msg']}"
        for item in errors[:_ERRORS_SHOWN]
    ]
    if len(errors) > _ERRORS_SHOWN:
        shown.append(f"and {len(errors) - _ERRORS_SHOWN} more")
    return "; ".join(shown)
