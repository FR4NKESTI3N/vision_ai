"""Turns the VLM's markdown tables into HTML, with rows and cells exactly as
written."""

import re
from html import escape

# A cell of the line under the header row, for example `---` or `:--:`.
_SEPARATOR_CELL = re.compile(r":?-+:?")
# A pipe that is not written as `\|`.
_PIPE = re.compile(r"(?<!\\)\|")


def markdown_table_to_html(text: str) -> str | None:
    """Return an HTML `<table>`, or None if the whole text is not one markdown
    table.

    Rows keep the cells they have: a short row stays short, so a missing cell
    shows in the score. Every cell is a `<td>`, also in the header row.
    """
    lines = text.strip().split("\n")
    if len(lines) < 2 or not all(_PIPE.search(line) for line in lines):
        return None
    rows = [_split_row(line) for line in lines]
    header, separator, *body = rows
    if not all(_SEPARATOR_CELL.fullmatch(cell) for cell in separator):
        return None
    return (
        "<table>"
        + "".join(_html_row(row) for row in [header, *body])
        + "</table>"
    )


def _split_row(line: str) -> list[str]:
    cells = _PIPE.split(line.strip())
    # The pipes at both ends are optional and do not start or end a cell.
    if len(cells) > 1 and not cells[0]:
        cells = cells[1:]
    if len(cells) > 1 and not cells[-1]:
        cells = cells[:-1]
    return [cell.strip().replace(r"\|", "|") for cell in cells]


def _html_row(cells: list[str]) -> str:
    return (
        "<tr>"
        + "".join(f"<td>{escape(cell, quote=False)}</td>" for cell in cells)
        + "</tr>"
    )
