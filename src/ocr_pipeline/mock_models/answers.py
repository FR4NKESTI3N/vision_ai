"""What the mock models answer: the ground truth with seeded mistakes. Pure
functions, no I/O.

The seed is the file name and page, so a page always gets the same answer.
"""

from dataclasses import dataclass
from random import Random

from ocr_pipeline.schemas import (
    BBox,
    Block,
    KeyValue,
    LayoutBlock,
    LayoutResponse,
    LayoutTag,
    PageResult,
    VlmBlockText,
    VlmExtraBlock,
    VlmResponse,
)
from ocr_pipeline.testdocs.truth import PAGE_HEIGHT, PAGE_WIDTH, table_rows


@dataclass(frozen=True, slots=True)
class Mistakes:
    """How often the models are wrong. Tests compare the measured scores with
    these."""

    # Layout
    box_shift_px: float = 2.0  # each edge moves by up to this much
    missed_block_rate: float = 0.02  # per block
    wrong_type_rate: float = 0.02  # per block
    extra_block_rate: float = 0.10  # per page
    # VLM
    # Per letter or digit, always replaced by another one.
    wrong_character_rate: float = 0.01
    dropped_cell_rate: float = 0.05  # per table, one cell
    dropped_row_rate: float = 0.05  # per table, one row
    reported_miss_rate: float = 0.90  # per block that layout missed


MISTAKES = Mistakes()
NO_MISTAKES = Mistakes(
    box_shift_px=0,
    missed_block_rate=0,
    wrong_type_rate=0,
    extra_block_rate=0,
    wrong_character_rate=0,
    dropped_cell_rate=0,
    dropped_row_rate=0,
    reported_miss_rate=1,
)

# A given block and a true block are the same one from this overlap on.
SAME_BLOCK_IOU = 0.3

_WRONG_TYPE = {
    LayoutTag.TITLE: LayoutTag.HEADING,
    LayoutTag.HEADING: LayoutTag.PARAGRAPH,
    LayoutTag.PARAGRAPH: LayoutTag.LIST,
    LayoutTag.LIST: LayoutTag.PARAGRAPH,
    LayoutTag.TABLE: LayoutTag.PARAGRAPH,
    LayoutTag.CAPTION: LayoutTag.PARAGRAPH,
    LayoutTag.FORMULA: LayoutTag.PARAGRAPH,
    LayoutTag.HEADER: LayoutTag.PARAGRAPH,
    LayoutTag.FOOTER: LayoutTag.FOOTNOTE,
    LayoutTag.FOOTNOTE: LayoutTag.FOOTER,
}
_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_DIGITS = "0123456789"


# --- Layout ---


def layout_answer(
    truth: PageResult,
    file_name: str,
    file_page: int,
    mistakes: Mistakes = MISTAKES,
) -> LayoutResponse:
    rng = Random(f"layout:{file_name}:{file_page}")
    found: list[tuple[str, BBox]] = []
    for block in truth.blocks:
        assert block.bbox is not None  # every true block has a box
        # Draw all numbers for every block, so one mistake does not change the
        # ones after it.
        missed, wrong_type = rng.random(), rng.random()
        bbox = _shifted(block.bbox, rng, mistakes.box_shift_px)
        if missed < mistakes.missed_block_rate:
            continue
        tag = LayoutTag(block.layout_tag)
        found.append(
            (
                _WRONG_TYPE[tag]
                if wrong_type < mistakes.wrong_type_rate
                else tag,
                bbox,
            )
        )
    if rng.random() < mistakes.extra_block_rate:
        # A stain in the empty right margin, taken for a figure.
        stain = (
            778.0,
            float(rng.randint(100, 1000)),
            32.0,
            float(rng.randint(20, 60)),
        )
        position = sum(bbox[1] <= stain[1] for _, bbox in found)
        found.insert(position, (LayoutTag.FIGURE, stain))
    return _layout_response(found)


def _layout_response(found: list[tuple[str, BBox]]) -> LayoutResponse:
    return LayoutResponse(
        blocks=[
            LayoutBlock(
                block_id=f"b{number}",
                layout_tag=tag,
                bbox=bbox,
                reading_order=number,
            )
            for number, (tag, bbox) in enumerate(found, start=1)
        ]
    )


def _shifted(bbox: BBox, rng: Random, by: float) -> BBox:
    x, y, width, height = bbox
    left = max(0.0, x + rng.uniform(-by, by))
    top = max(0.0, y + rng.uniform(-by, by))
    right = min(PAGE_WIDTH, x + width + rng.uniform(-by, by))
    bottom = min(PAGE_HEIGHT, y + height + rng.uniform(-by, by))
    return (
        round(left, 1),
        round(top, 1),
        round(right - left, 1),
        round(bottom - top, 1),
    )


# --- VLM ---


def vlm_answer(
    truth: PageResult,
    given: list[LayoutBlock],
    file_name: str,
    file_page: int,
    mistakes: Mistakes = MISTAKES,
) -> VlmResponse:
    """Answers for the block IDs it was given, matched to the truth by
    position."""
    seed = f"vlm:{file_name}:{file_page}"
    matches = _match(given, truth.blocks)
    # Nothing to read where the truth has nothing.
    texts = {block.block_id: "" for block in given}
    extra_blocks: list[VlmExtraBlock] = []
    before: str | None = None  # the given block before the current one
    for block in truth.blocks:
        # Seeded per block, so its text does not depend on what layout did with
        # other blocks.
        rng = Random(f"{seed}:{block.reading_order}")
        reported = rng.random() < mistakes.reported_miss_rate
        match = matches.get(block.block_id)
        if match is not None:
            texts[match.block_id] = _read(
                block, match.layout_tag, rng, mistakes
            )
            before = match.block_id
        elif reported:
            text = _read(block, block.layout_tag, rng, mistakes)
            extra_blocks.append(
                VlmExtraBlock(
                    after=before, layout_tag=block.layout_tag, text=text
                )
            )
    rng = Random(f"{seed}:key_values")
    return VlmResponse(
        blocks=[
            VlmBlockText(block_id=key, text=text) for key, text in texts.items()
        ],
        extra_blocks=extra_blocks,
        key_values=[
            KeyValue(
                key=pair.key,
                value=_misread(pair.value, rng, mistakes.wrong_character_rate),
            )
            for pair in truth.key_values
        ],
    )


def _match(
    given: list[LayoutBlock], truth: list[Block]
) -> dict[str, LayoutBlock]:
    """True block ID -> given block, one to one, highest overlap first."""
    pairs = []
    for block in truth:
        assert block.bbox is not None
        for candidate in given:
            overlap = _iou(block.bbox, candidate.bbox)
            if overlap >= SAME_BLOCK_IOU:
                pairs.append((overlap, block.block_id, candidate))
    pairs.sort(key=lambda pair: -pair[0])
    matches: dict[str, LayoutBlock] = {}
    used: set[str] = set()
    for _, true_id, candidate in pairs:
        if true_id not in matches and candidate.block_id not in used:
            matches[true_id] = candidate
            used.add(candidate.block_id)
    return matches


def _iou(a: BBox, b: BBox) -> float:
    width = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    height = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (a[2] * a[3] + b[2] * b[3] - shared)


def _read(block: Block, asked_tag: str, rng: Random, mistakes: Mistakes) -> str:
    """The block's text, in the form that fits the type the VLM was told."""
    assert block.text is not None  # every true block has text
    if block.layout_tag != LayoutTag.TABLE:
        return _misread(block.text, rng, mistakes.wrong_character_rate)
    rows = table_rows(block.text)
    if rng.random() < mistakes.dropped_cell_rate:
        del rng.choice(rows[1:])[rng.randrange(len(rows[0]))]
    if rng.random() < mistakes.dropped_row_rate:
        del rows[rng.randrange(1, len(rows))]
    rows = [
        [_misread(cell, rng, mistakes.wrong_character_rate) for cell in row]
        for row in rows
    ]
    if asked_tag == LayoutTag.TABLE:
        return markdown_table(rows)
    return "\n".join(" ".join(row) for row in rows)


def _misread(text: str, rng: Random, rate: float) -> str:
    """Replace letters and digits one for one. The length stays the same."""
    return "".join(
        _other_character(character, rng)
        if character.isalnum() and rng.random() < rate
        # Everything else stays, so a mistake never breaks a table.
        else character
        for character in text
    )


def _other_character(character: str, rng: Random) -> str:
    if character.isupper():
        return _other_character(character.lower(), rng).upper()
    alphabet = _DIGITS if character.isdigit() else _LETTERS
    return rng.choice(alphabet.replace(character, ""))


def markdown_table(rows: list[list[str]]) -> str:
    """The first row is the header. Pipes inside cells are escaped."""
    lines = [
        "| " + " | ".join(cell.replace("|", r"\|") for cell in row) + " |"
        for row in rows
    ]
    lines.insert(1, "|" + " --- |" * len(rows[0]))
    return "\n".join(lines)


# --- Files we did not generate: made-up answers that say so ---

# Type, and box as shares of the page width and height.
_MADE_UP_PAGE: list[tuple[LayoutTag, BBox]] = [
    (LayoutTag.TITLE, (0.10, 0.06, 0.60, 0.04)),
    (LayoutTag.PARAGRAPH, (0.10, 0.13, 0.80, 0.12)),
    (LayoutTag.HEADING, (0.10, 0.29, 0.40, 0.03)),
    (LayoutTag.PARAGRAPH, (0.10, 0.34, 0.80, 0.15)),
    (LayoutTag.TABLE, (0.10, 0.53, 0.80, 0.20)),
    (LayoutTag.PARAGRAPH, (0.10, 0.77, 0.80, 0.12)),
    (LayoutTag.FOOTER, (0.10, 0.94, 0.30, 0.02)),
]
_MADE_UP_TABLE = [
    ["Sample column", "Made-up value"],
    ["Sample row from the mock model", "1"],
    ["Another sample row from the mock model", "2"],
]


def made_up_layout(width: int, height: int) -> LayoutResponse:
    return _layout_response(
        [
            (
                tag,
                (
                    round(x * width, 1),
                    round(y * height, 1),
                    round(w * width, 1),
                    round(h * height, 1),
                ),
            )
            for tag, (x, y, w, h) in _MADE_UP_PAGE
        ]
    )


def made_up_vlm(given: list[LayoutBlock]) -> VlmResponse:
    return VlmResponse(
        blocks=[
            VlmBlockText(
                block_id=block.block_id,
                text=markdown_table(_MADE_UP_TABLE)
                if block.layout_tag == LayoutTag.TABLE
                else f"Sample {block.layout_tag} from the mock model. This "
                "text is made up.",
            )
            for block in given
        ],
        key_values=[
            KeyValue(key="Sample key", value="Made up by the mock model")
        ],
    )
