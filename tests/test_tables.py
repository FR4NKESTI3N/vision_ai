import pytest

from ocr_pipeline.documents.tables import markdown_table_to_html


def html(*rows: list[str]) -> str:
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table>{body}</table>"


def test_header_and_rows_become_td_cells_and_the_separator_is_dropped() -> None:
    text = "| Item | Qty |\n|---|:--:|\n| Pen | 2 |\n| Ink | 1 |"
    assert markdown_table_to_html(text) == html(
        ["Item", "Qty"], ["Pen", "2"], ["Ink", "1"]
    )


def test_rows_keep_the_cells_they_have() -> None:
    text = "| a | b | c |\n|---|---|---|\n| 1 |\n| 1 | 2 | 3 | 4 |\n| | x | |"
    expected = html(["a", "b", "c"], ["1"], ["1", "2", "3", "4"], ["", "x", ""])
    assert markdown_table_to_html(text) == expected


def test_a_header_that_lost_a_cell_is_still_a_table() -> None:
    assert markdown_table_to_html("| a |\n|---|---|\n| 1 | 2 |") == html(
        ["a"], ["1", "2"]
    )


def test_cell_text_is_escaped() -> None:
    text = "| <script>x</script> |\n|---|\n| a & b &lt; |"
    expected = html(["&lt;script&gt;x&lt;/script&gt;"], ["a &amp; b &amp;lt;"])
    assert markdown_table_to_html(text) == expected


def test_escaped_pipes_belong_to_the_cell() -> None:
    text = "| a \\| b | c |\n|---|---|\n| \\| | d \\||"
    assert markdown_table_to_html(text) == html(["a | b", "c"], ["|", "d |"])


@pytest.mark.parametrize(
    "text",
    [
        "a | b\n--- | ---\n1 | 2",
        "\n | a | b | \r\n|:--|--:|\r\n| 1 | 2 |\r\n\n",
    ],
    ids=["no outer pipes", "spaces and Windows line ends"],
)
def test_other_ways_to_write_the_same_table(text: str) -> None:
    assert markdown_table_to_html(text) == html(["a", "b"], ["1", "2"])


def test_a_header_alone_is_a_table_with_one_row() -> None:
    assert markdown_table_to_html("| a | b |\n|---|---|") == html(["a", "b"])


@pytest.mark.parametrize(
    "text",
    [
        "",
        "plain text",
        "| a | b |",
        "| a | b |\n| 1 | 2 |",
        "|---|---|\n| a | b |",
        "| a | b |\n|---| x |\n| 1 | 2 |",
        "| a | b |\n|---|---|\n| 1 | 2 |\nand a note below",
        "a \\| b\n--- \\| ---",
        "<table><tr><td>a</td></tr></table>",
    ],
)
def test_anything_else_is_not_a_table(text: str) -> None:
    assert markdown_table_to_html(text) is None
