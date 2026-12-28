import random
import time

import pytest
from evaluation_helpers import html_table

from ocr_pipeline.evaluation.tables import parse_table


@pytest.mark.parametrize(
    ("html", "rows"),
    [
        ("<table><tr><th>a</th><td>b</td></tr><tr><td>c</td></tr></table>",
         [["a", "b"], ["c"]]),
        ("<TABLE class='x'><thead><TR><TD colspan=2>a &lt;b&gt; &amp;"
         "</TD></TR></TABLE>",
         [["a <b> &"]]),
        ("<table><tr><td></td><td/><td>x</td></tr><tr></tr></table>",
         [["", "", "x"], []]),
        ("<table><tr><td>a<td>b<tr><td>c", [["a", "b"], ["c"]]),  # no end tags
        ("<table><td>a</td><td>b</td></table>", [["a", "b"]]),  # no row
        ("<table><tr><td>x<sup>2</sup></td></tr></table>", [["x2"]]),
        ("<table><tr><td>a<br>b</td></tr></table>", [["a b"]]),
        ("<table></table>", []),
        ("", None),
        ("plain text, 3 < 4", None),
        (None, None),
    ],
)  # fmt: skip
def test_rows_and_cells_as_written(
    html: str | None, rows: list[list[str]] | None
) -> None:
    assert parse_table(html) == rows


def test_table_inside_a_cell_adds_text_but_no_rows() -> None:
    inner = "<table><tr><td>b</td><td>c</td></tr></table>"
    rows = parse_table(f"<table><tr><td>a{inner}d</td><td>e</td></tr></table>")
    assert rows == [["a b c d", "e"]]


def test_random_broken_html_never_raises() -> None:
    pieces = [
        "<", "</", ">", "<table>", "</table>", "<tr>", "</tr>", "<td>", "</td>",
        "<th", "text", "&amp;", "&#0;", "&#xffffffff;", "<!--", "-->", "<![",
        "<![CDATA[", "]]>", "<!", "<?",
        "'", '"', "=", "<script>", "</script>", "<title>", "\0", "<!DOCTYPE",
    ]  # fmt: skip
    rng = random.Random(21)
    for _ in range(20_000):
        parse_table(
            "<table>" + "".join(rng.choices(pieces, k=rng.randint(1, 15)))
        )


@pytest.mark.parametrize(
    "piece",
    [
        "<",
        "<a",
        "</",
        "<!--",
        "<![CDATA[",
        "<?",
        "&",
        "<a b='",
        "<table><tr><td>",
        "<tr",
    ],
)
def test_hostile_html_takes_linear_time(piece: str) -> None:
    # Quadratic work on 400,000 characters or more would take minutes.
    start = time.perf_counter()
    parse_table("<table><tr><td>" + piece * 400_000)
    assert time.perf_counter() - start < 10


def test_large_table() -> None:
    rows = parse_table(html_table([20] * 1000))
    assert rows is not None
    assert [len(row) for row in rows] == [20] * 1000
