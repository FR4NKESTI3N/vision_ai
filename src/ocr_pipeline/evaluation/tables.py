"""Reads the rows and cells of an HTML table, exactly as written."""

from html.parser import HTMLParser

# Tags that separate words inside a cell. Others, such as <b> or <sup>, do not.
_WORD_BREAKS = frozenset({"br", "p", "div", "li", "table", "tr", "td", "th"})


def parse_table(text: str | None) -> list[list[str]] | None:
    """The cell texts of each row, with single spaces, or None if there is no
    HTML table.

    Rows are never padded. A table written inside a cell adds its text to that
    cell, but no rows or cells: a nested table is a block of its own.
    """
    if text is None:
        return None
    parser = _TableParser()
    parser.feed(text)
    parser.close()
    parser.end_row()
    return parser.rows if parser.found_table else None


class _TableParser(HTMLParser):
    """Accepts missing end tags, like a browser: a new cell or row ends the one
    before it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found_table = False
        self.rows: list[list[str]] = []
        # The open row, already part of `rows`.
        self._row: list[str] | None = None
        self._cell: list[str] | None = None  # pieces of text of the open cell
        self._inner_tables = 0  # tables open inside the open cell

    def handle_starttag(self, tag: str, attrs: object) -> None:
        self._separate_words(tag)
        if tag == "table":
            self.found_table = True
            if self._cell is not None:
                self._inner_tables += 1
        elif self._inner_tables:
            return
        elif tag == "tr":
            self._start_row()
        elif tag in ("td", "th"):
            self._end_cell()
            if self._row is None:
                self._start_row()
            self._cell = []

    def handle_endtag(self, tag: str) -> None:
        self._separate_words(tag)
        if self._inner_tables:
            self._inner_tables -= tag == "table"
        elif tag in ("td", "th"):
            self._end_cell()
        elif tag in ("tr", "table"):
            self.end_row()

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)

    def end_row(self) -> None:
        self._end_cell()
        self._row = None

    def _start_row(self) -> None:
        self.end_row()
        self._row = []
        self.rows.append(self._row)

    def _end_cell(self) -> None:
        if self._row is not None and self._cell is not None:
            self._row.append(" ".join("".join(self._cell).split()))
        self._cell = None
        self._inner_tables = 0

    def _separate_words(self, tag: str) -> None:
        if self._cell is not None and tag in _WORD_BREAKS:
            self._cell.append(" ")
