"""Builds page results from the answers of the two models. Pure functions, no
I/O."""

from ocr_pipeline.documents.tables import markdown_table_to_html
from ocr_pipeline.schemas import (
    Block,
    LayoutBlock,
    LayoutResponse,
    LayoutResult,
    LayoutTag,
    PageResult,
    VlmExtraBlock,
    VlmResponse,
)


def assign_parents(blocks: list[Block]) -> list[Block]:
    """Return copies in reading order with `parent` set.

    Uses only the tag and the reading order, so ground truth can be built with
    it too.
    A new title starts over: headings before it no longer count.
    """
    title: str | None = None
    heading: str | None = None
    result = []
    for block in sorted(blocks, key=lambda b: b.reading_order):
        match block.layout_tag:
            case LayoutTag.TITLE:
                parent = None
                title, heading = block.block_id, None
            case LayoutTag.HEADER | LayoutTag.FOOTER:
                parent = None
            case LayoutTag.HEADING:
                parent = title
                heading = block.block_id
            case _:
                parent = heading or title
        result.append(block.model_copy(update={"parent": parent}))
    return result


def layout_result(
    page_num: int, response: LayoutResponse, width: int, height: int
) -> LayoutResult:
    """Give the blocks unique IDs ("b1" becomes "p3-b1") and an order of 1..n
    without gaps."""
    blocks: list[LayoutBlock] = []
    used: set[str] = set()
    for order, block in enumerate(
        sorted(response.blocks, key=lambda b: b.reading_order), start=1
    ):
        block_id = _unused_id(f"p{page_num}-{block.block_id}", used)
        used.add(block_id)
        blocks.append(
            block.model_copy(
                update={"block_id": block_id, "reading_order": order}
            )
        )
    return LayoutResult(image_width=width, image_height=height, blocks=blocks)


def full_page(
    page_num: int, layout: LayoutResult, vlm: VlmResponse
) -> PageResult:
    """Merge both answers by block ID. IDs that layout did not send are ignored.

    `layout` comes from `layout_result`, so its blocks are in order and have
    unique IDs.
    """
    texts: dict[str, str] = {}
    for answer in vlm.blocks:
        texts.setdefault(answer.block_id, answer.text)

    known = {block.block_id for block in layout.blocks}
    last = layout.blocks[-1].block_id if layout.blocks else None
    extras: dict[str | None, list[VlmExtraBlock]] = {}
    for extra in vlm.extra_blocks:
        # `after` may name a block that does not exist. Then the extra block
        # goes to the end.
        after = (
            extra.after if extra.after is None or extra.after in known else last
        )
        extras.setdefault(after, []).append(extra)

    ordered: list[LayoutBlock | VlmExtraBlock] = [*extras.get(None, [])]
    for block in layout.blocks:
        ordered += [block, *extras.get(block.block_id, [])]

    blocks: list[Block] = []
    extra_count = 0
    for order, item in enumerate(ordered, start=1):
        if isinstance(item, LayoutBlock):
            block_id, bbox, text = (
                item.block_id,
                item.bbox,
                texts.get(item.block_id, ""),
            )
        else:
            extra_count += 1
            block_id = _unused_id(f"p{page_num}-x{extra_count}", known)
            bbox, text = None, item.text
        blocks.append(
            Block(
                block_id=block_id,
                layout_tag=item.layout_tag,
                reading_order=order,
                bbox=bbox,
                text=_final_text(item.layout_tag, text),
            )
        )
    return PageResult(
        page_num=page_num,
        image_width=layout.image_width,
        image_height=layout.image_height,
        blocks=assign_parents(blocks),
        key_values=vlm.key_values,
    )


def degraded_page(page_num: int, layout: LayoutResult) -> PageResult:
    """The fallback when the VLM gave no answer: everything from layout, no
    text."""
    blocks = [Block(**block.model_dump()) for block in layout.blocks]
    return PageResult(
        page_num=page_num,
        status="degraded",
        confidence="low",
        image_width=layout.image_width,
        image_height=layout.image_height,
        blocks=assign_parents(blocks),
    )


def failed_page(page_num: int) -> PageResult:
    return PageResult(page_num=page_num, status="failed", confidence="low")


def _final_text(layout_tag: str, text: str) -> str:
    if layout_tag != LayoutTag.TABLE:
        return text
    # Not a markdown table: keep the text rather than lose it.
    return markdown_table_to_html(text) or text


def _unused_id(wanted: str, used: set[str]) -> str:
    """Models should not repeat an ID, but if one does, "p3-b1" becomes
    "p3-b1-2"."""
    candidate, number = wanted, 1
    while candidate in used:
        number += 1
        candidate = f"{wanted}-{number}"
    return candidate
