"""Short ways to write blocks, pages and tables."""

from collections.abc import Sequence

from ocr_pipeline.schemas import BBox, Block, PageResult


def html_table(rows: Sequence[int], text: str = "x") -> str:
    """A table with the given number of cells in each row."""
    lines = ("<tr>" + f"<td>{text}</td>" * cells + "</tr>" for cells in rows)
    return "<table>" + "".join(lines) + "</table>"


def block(
    block_id: str,
    order: int,
    tag: str = "paragraph",
    parent: str | None = None,
    text: str | None = None,
    bbox: BBox | None = None,
) -> Block:
    return Block(
        block_id=block_id,
        layout_tag=tag,
        reading_order=order,
        parent=parent,
        text=text,
        bbox=bbox,
    )


def page(
    *blocks: Block, number: int = 1, size: tuple[int, int] | None = (100, 100)
) -> PageResult:
    width, height = size or (None, None)
    return PageResult(
        page_num=number,
        image_width=width,
        image_height=height,
        blocks=list(blocks),
    )
