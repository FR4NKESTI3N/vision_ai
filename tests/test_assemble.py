import random

from ocr_pipeline.documents.assemble import (
    assign_parents,
    degraded_page,
    failed_page,
    full_page,
    layout_result,
)
from ocr_pipeline.schemas import (
    Block,
    KeyValue,
    LayoutBlock,
    LayoutResponse,
    LayoutResult,
    PageResult,
    VlmBlockText,
    VlmExtraBlock,
    VlmResponse,
)


def layout(*blocks: tuple[str, str, int]) -> LayoutResult:
    """Page 3 with (block ID, tag, reading order) blocks."""
    answer = [
        LayoutBlock(
            block_id=i, layout_tag=tag, bbox=(1, 2, 3, 4), reading_order=order
        )
        for i, tag, order in blocks
    ]
    return layout_result(3, LayoutResponse(blocks=answer), 827, 1170)


def vlm(
    texts: dict[str, str], *extra: tuple[str | None, str, str]
) -> VlmResponse:
    return VlmResponse(
        blocks=[
            VlmBlockText(block_id=i, text=text) for i, text in texts.items()
        ],
        extra_blocks=[
            VlmExtraBlock(after=a, layout_tag=tag, text=text)
            for a, tag, text in extra
        ],
    )


def parents(*tags: str) -> list[str | None]:
    """Parents of blocks b1, b2, ... with these tags."""
    blocks = [
        Block(block_id=f"b{n}", layout_tag=tag, reading_order=n)
        for n, tag in enumerate(tags, 1)
    ]
    return [block.parent for block in assign_parents(blocks)]


def ids_and_order(page: PageResult) -> list[tuple[str, int]]:
    return [(block.block_id, block.reading_order) for block in page.blocks]


# --- Parents ---


def test_parents_follow_title_and_headings() -> None:
    tags = [
        "header",
        "title",
        "paragraph",
        "heading",
        "table",
        "heading",
        "list",
        "footer",
    ]
    assert parents(*tags) == [None, None, "b2", "b2", "b4", "b2", "b6", None]


def test_blocks_before_any_title_or_heading_have_no_parent() -> None:
    assert parents("paragraph", "heading", "unknown-tag") == [None, None, "b2"]


def test_a_second_title_starts_over() -> None:
    assert parents("title", "heading", "title", "paragraph") == [
        None,
        "b1",
        None,
        "b3",
    ]


def test_parents_depend_only_on_tag_and_reading_order() -> None:
    tags = [
        "title",
        "paragraph",
        "heading",
        "table",
        "caption",
        "heading",
        "list",
    ]
    blocks = [
        Block(block_id=f"b{n}", layout_tag=tag, reading_order=n)
        for n, tag in enumerate(tags, 1)
    ]
    expected = assign_parents(blocks)
    for block in blocks:
        block.parent, block.text, block.bbox = "wrong", "other", (9, 9, 9, 9)
    random.Random(1).shuffle(blocks)
    result = assign_parents(blocks)
    assert [(b.block_id, b.parent) for b in result] == [
        (b.block_id, b.parent) for b in expected
    ]
    assert all(block.parent == "wrong" for block in blocks), (
        "the input must not change"
    )


# --- Layout answer ---


def test_layout_ids_get_the_page_and_the_order_has_no_gaps() -> None:
    result = layout(("b2", "paragraph", 9), ("b1", "title", 4))
    assert [(b.block_id, b.reading_order) for b in result.blocks] == [
        ("p3-b1", 1),
        ("p3-b2", 2),
    ]
    assert (result.image_width, result.image_height) == (827, 1170)


def test_duplicate_layout_ids_and_orders_are_repaired() -> None:
    result = layout(
        ("b1", "title", 1),
        ("b1", "list", 1),
        ("b1-2", "table", 1),
        ("b1", "list", 1),
    )
    ids = [block.block_id for block in result.blocks]
    assert ids[:2] == ["p3-b1", "p3-b1-2"]
    assert len(set(ids)) == 4
    assert [block.reading_order for block in result.blocks] == [1, 2, 3, 4]
    assert [block.layout_tag for block in result.blocks] == [
        "title",
        "list",
        "table",
        "list",
    ]


# --- Full page ---


def test_full_page_joins_both_answers_by_block_id() -> None:
    answer = vlm(
        {"p3-b2": "Text", "p3-b1": "Invoice", "p3-b99": "from nowhere"}
    )
    answer.key_values = [KeyValue(key="No", value="123")]
    page = full_page(
        3, layout(("b1", "title", 1), ("b2", "paragraph", 2)), answer
    )

    assert (page.page_num, page.status, page.confidence) == (3, "done", "high")
    assert (page.image_width, page.image_height) == (827, 1170)
    assert [(b.block_id, b.text, b.parent) for b in page.blocks] == [
        ("p3-b1", "Invoice", None),
        ("p3-b2", "Text", "p3-b1"),
    ]
    assert page.blocks[0].bbox == (1, 2, 3, 4)
    assert page.key_values == [KeyValue(key="No", value="123")]


def test_blocks_the_vlm_did_not_mention_have_empty_text() -> None:
    page = full_page(3, layout(("b1", "title", 1)), vlm({}))
    assert page.blocks[0].text == ""


def test_the_first_answer_for_a_block_counts() -> None:
    answer = VlmResponse(
        blocks=[
            VlmBlockText(block_id="p3-b1", text="first"),
            VlmBlockText(block_id="p3-b1", text="second"),
        ]
    )
    assert (
        full_page(3, layout(("b1", "title", 1)), answer).blocks[0].text
        == "first"
    )


def test_extra_blocks_go_after_the_block_they_name() -> None:
    answer = vlm(
        {},
        ("p3-b1", "heading", "A"),
        ("p3-nope", "paragraph", "at the end"),
        (None, "title", "first"),
        ("p3-b1", "paragraph", "B"),
    )
    page = full_page(
        3, layout(("b1", "paragraph", 1), ("b2", "paragraph", 2)), answer
    )

    order = ["p3-x1", "p3-b1", "p3-x2", "p3-x3", "p3-b2", "p3-x4"]
    assert ids_and_order(page) == [
        (block_id, n) for n, block_id in enumerate(order, 1)
    ]
    assert [b.text for b in page.blocks] == [
        "first",
        "",
        "A",
        "B",
        "",
        "at the end",
    ]
    assert [b.bbox is None for b in page.blocks] == [
        True,
        False,
        True,
        True,
        False,
        True,
    ]
    # The extra heading is a parent like any other.
    assert [b.parent for b in page.blocks] == [
        None,
        "p3-x1",
        "p3-x1",
        "p3-x2",
        "p3-x2",
        "p3-x2",
    ]


def test_extra_blocks_on_a_page_where_layout_found_nothing() -> None:
    answer = vlm({}, ("p3-b7", "title", "T"), (None, "paragraph", "P"))
    page = full_page(3, layout(), answer)
    assert [(b.block_id, b.text) for b in page.blocks] == [
        ("p3-x1", "T"),
        ("p3-x2", "P"),
    ]


def test_an_extra_block_never_takes_a_layout_id() -> None:
    page = full_page(
        3, layout(("x1", "title", 1)), vlm({}, ("p3-x1", "list", "L"))
    )
    assert ids_and_order(page) == [("p3-x1", 1), ("p3-x1-2", 2)]


def test_tables_become_html_and_other_blocks_do_not() -> None:
    markdown = "| a |\n|---|\n| 1 < 2 |"
    blocks = layout(("b1", "table", 1), ("b2", "paragraph", 2))
    answer = vlm(
        {"p3-b1": markdown, "p3-b2": markdown}, ("p3-b2", "table", markdown)
    )
    html = "<table><tr><td>a</td></tr><tr><td>1 &lt; 2</td></tr></table>"
    assert [b.text for b in full_page(3, blocks, answer).blocks] == [
        html,
        markdown,
        html,
    ]


def test_a_table_that_is_not_markdown_keeps_its_text() -> None:
    page = full_page(3, layout(("b1", "table", 1)), vlm({"p3-b1": "a b\n1 2"}))
    assert page.status == "done"
    assert page.blocks[0].text == "a b\n1 2"


# --- Fallbacks ---


def test_degraded_page_keeps_the_layout_without_text() -> None:
    page = degraded_page(3, layout(("b1", "heading", 1), ("b2", "table", 2)))
    assert (page.page_num, page.status, page.confidence) == (
        3,
        "degraded",
        "low",
    )
    assert (page.image_width, page.image_height) == (827, 1170)
    assert [(b.block_id, b.text, b.parent) for b in page.blocks] == [
        ("p3-b1", None, None),
        ("p3-b2", None, "p3-b1"),
    ]
    assert page.blocks[1].bbox == (1, 2, 3, 4)


def test_failed_page_is_empty() -> None:
    page = failed_page(3)
    assert (page.page_num, page.status, page.confidence) == (3, "failed", "low")
    assert page.blocks == []
