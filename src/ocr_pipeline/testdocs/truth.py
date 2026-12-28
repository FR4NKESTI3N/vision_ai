"""Ground truth of the generated test documents: a pure function of the file
name.

`testdoc-s7-20p.pdf` is seed 7 with 20 pages. `testdoc-s7-20p-page3.png` is page
3 of the same document as an image. `testdoc-s7-20p-heavy.pdf` is the same
document again, as large scans.
The mock models work the truth out from the name, so no files have to be shared
with them.

Imports only the standard library and `schemas.py`: the mock runs without
reportlab.
"""

import html
import re
import textwrap
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum
from random import Random
from typing import Self

from ocr_pipeline.schemas import (
    BBox,
    Block,
    Document,
    KeyValue,
    LayoutTag,
    PageResult,
)

# A4 at 100 DPI. All boxes are in these pixels.
PAGE_WIDTH = 827
PAGE_HEIGHT = 1169
LEFT = 66
TEXT_WIDTH = 695

# All text is Courier: every character is 0.6 em wide, so line breaks need no
# font files.
CHAR_WIDTH_EM = 0.6
LINE_HEIGHT_EM = 1.35
TEXT_PADDING = 3  # left and right of the text, inside its box
TABLE_ROW_HEIGHT = 25
DEFAULT_FONT_PX = 14.0
FONT_PX: dict[str, float] = {
    LayoutTag.TITLE: 25.0,
    LayoutTag.HEADING: 17.0,
    LayoutTag.TABLE: 13.0,
    LayoutTag.FORMULA: 17.0,
    LayoutTag.CAPTION: 12.0,
    LayoutTag.HEADER: 11.0,
    LayoutTag.FOOTER: 11.0,
    LayoutTag.FOOTNOTE: 11.0,
}


class PageKind(StrEnum):
    CONTRACT = "contract"
    INVOICE = "invoice"
    SCIENTIFIC = "scientific"
    SCANNED_FORM = "scanned_form"
    HANDWRITTEN_FORM = "handwritten_form"


@dataclass(frozen=True, slots=True)
class DocSpec:
    seed: int
    pages: int
    image_page: int | None = None  # set: the file is an image of this page only
    heavy: bool = False

    @property
    def stem(self) -> str:
        return f"testdoc-s{self.seed}-{self.pages}p" + (
            "-heavy" if self.heavy else ""
        )

    @property
    def file_name(self) -> str:
        if self.image_page is not None:
            return f"{self.stem}-page{self.image_page}.png"
        return f"{self.stem}.pdf"

    @property
    def file_pages(self) -> int:
        """Pages in this file."""
        return self.pages if self.image_page is None else 1

    def image(self, page: int) -> Self:
        """The file that holds this page when the document is a set of
        images."""
        return replace(self, image_page=page, heavy=False)


_NAME = re.compile(
    r"testdoc-s(?P<seed>\d{1,9})-(?P<pages>\d{1,6})p"
    r"(?:(?P<heavy>-heavy)?\.pdf|-page(?P<page>\d{1,6})\.png)"
)


def parse_name(file_name: str) -> DocSpec | None:
    """None if the file is not one of ours."""
    match = _NAME.fullmatch(file_name)
    if match is None:
        return None
    pages = int(match["pages"])
    image_page = int(match["page"]) if match["page"] else None
    if pages < 1 or (image_page is not None and not 1 <= image_page <= pages):
        return None
    return DocSpec(
        int(match["seed"]), pages, image_page, heavy=match["heavy"] is not None
    )


def page_kind(seed: int, page: int) -> PageKind:
    """Kinds take turns, so every five pages in a row hold one of each."""
    kinds = list(PageKind)
    return kinds[(seed + page - 1) % len(kinds)]


def truth_page(spec: DocSpec, file_page: int) -> PageResult:
    """The truth for one page of the file, with its number inside the whole
    document."""
    if not 1 <= file_page <= spec.file_pages:
        raise ValueError(f"{spec.file_name} has no page {file_page}")
    page = file_page if spec.image_page is None else spec.image_page
    builder = _PageBuilder(spec.seed, spec.pages, page)
    _BUILDERS[page_kind(spec.seed, page)](builder)
    return builder.result()


def truth_document(spec: DocSpec) -> Document:
    return Document(
        pages=[truth_page(spec, page) for page in range(1, spec.file_pages + 1)]
    )


# --- Tables: the one place that writes and reads our HTML ---


def table_html(rows: list[list[str]]) -> str:
    """The same form that `documents/tables.py` makes from markdown."""
    body = "".join(
        "<tr>"
        + "".join(f"<td>{html.escape(cell, quote=False)}</td>" for cell in row)
        + "</tr>"
        for row in rows
    )
    return f"<table>{body}</table>"


def table_rows(text: str) -> list[list[str]]:
    """The cells of a table written by `table_html`."""
    return [
        [html.unescape(cell) for cell in re.findall(r"<td>(.*?)</td>", row)]
        for row in re.findall(r"<tr>(.*?)</tr>", text)
    ]


# --- Text size ---


def font_px(tag: str) -> float:
    return FONT_PX.get(tag, DEFAULT_FONT_PX)


def wrap_text(text: str, tag: str, width: float) -> list[str]:
    """Break a block's text into drawn lines. Line breaks in the text are
    kept."""
    columns = int(width / (font_px(tag) * CHAR_WIDTH_EM))
    return [
        line
        for part in text.split("\n")
        for line in textwrap.wrap(
            part, columns, break_long_words=False, break_on_hyphens=False
        )
    ]


# --- Pages ---


class _PageBuilder:
    """Places blocks from top to bottom and numbers them in that order."""

    def __init__(self, seed: int, pages: int, page: int) -> None:
        # The same on every page of the document.
        self.document = Random(f"testdoc-{seed}")
        self.random = Random(f"testdoc-{seed}-{page}")
        self.page = page
        self.pages = pages
        self._blocks: list[Block] = []
        self._key_values: list[KeyValue] = []
        self._title: str | None = None
        # The last heading, or the title before any heading.
        self._section: str | None = None
        self._y = 50.0

    def result(self) -> PageResult:
        return PageResult(
            page_num=self.page,
            image_width=PAGE_WIDTH,
            image_height=PAGE_HEIGHT,
            blocks=self._blocks,
            key_values=self._key_values,
        )

    def header(self, text: str) -> None:
        self._text(LayoutTag.HEADER, text, parent=None, gap=22)

    def footer(self) -> None:
        self._y = PAGE_HEIGHT - 60.0
        self._text(
            LayoutTag.FOOTER, f"Page {self.page} of {self.pages}", parent=None
        )

    def title(self, text: str) -> None:
        self._title = self._section = self._text(
            LayoutTag.TITLE, text, parent=None, gap=20
        )

    def heading(self, text: str) -> None:
        self._y += 8
        self._section = self._text(
            LayoutTag.HEADING, text, parent=self._title, gap=10
        )

    def body(self, tag: LayoutTag, text: str, gap: float = 14) -> None:
        self._text(tag, text, parent=self._section, gap=gap)

    def field(self, key: str, value: str, gap: float = 10) -> None:
        self.body(LayoutTag.PARAGRAPH, f"{key}: {value}", gap)
        self._key_values.append(KeyValue(key=key, value=value))

    def table(self, rows: list[list[str]], gap: float = 18) -> None:
        height = len(rows) * TABLE_ROW_HEIGHT
        self._add(
            LayoutTag.TABLE,
            table_html(rows),
            TEXT_WIDTH,
            height,
            self._section,
            gap,
        )

    def _text(
        self, tag: LayoutTag, text: str, parent: str | None, gap: float = 0
    ) -> str:
        lines = wrap_text(text, tag, TEXT_WIDTH - 2 * TEXT_PADDING)
        # As wide as the longest line, like a layout model would draw it.
        width = (
            max(map(len, lines)) * font_px(tag) * CHAR_WIDTH_EM
            + 2 * TEXT_PADDING
        )
        height = len(lines) * font_px(tag) * LINE_HEIGHT_EM
        return self._add(tag, text, width, height, parent, gap)

    def _add(
        self,
        tag: LayoutTag,
        text: str,
        width: float,
        height: float,
        parent: str | None,
        gap: float,
    ) -> str:
        number = len(self._blocks) + 1
        block_id = f"p{self.page}-b{number}"
        bbox: BBox = (
            LEFT,
            round(self._y, 1),
            round(width, 1),
            round(height, 1),
        )
        self._blocks.append(
            Block(
                block_id=block_id,
                layout_tag=tag,
                reading_order=number,
                bbox=bbox,
                parent=parent,
                text=text,
            )
        )
        self._y += height + gap
        return block_id


def _contract(page: _PageBuilder) -> None:
    rng = page.random
    page.header(f"Services Agreement No. {page.document.randint(1000, 9999)}")
    first_section = (page.page - 1) * 3 + 1
    if rng.random() < 0.5:
        page.title(
            rng.choice(
                [
                    "Master Services Agreement",
                    "Terms of Supply",
                    "Licence Terms",
                ]
            )
        )
    sentences = rng.sample(_CONTRACT_SENTENCES, 12)
    for index, topic in enumerate(rng.sample(_CONTRACT_TOPICS, 3)):
        page.heading(f"{first_section + index}. {topic}")
        part = sentences[index * 4 : index * 4 + 4]
        page.body(
            LayoutTag.PARAGRAPH, " ".join(part[:2]).format(n=rng.randint(5, 90))
        )
        page.body(
            LayoutTag.PARAGRAPH, " ".join(part[2:]).format(n=rng.randint(5, 90))
        )
        if index == 1:
            items = rng.sample(_CONTRACT_ITEMS, 3)
            lines = [
                f"({letter}) {item}"
                for letter, item in zip("abc", items, strict=True)
            ]
            page.body(LayoutTag.LIST, "\n".join(lines))
    page.footer()


def _invoice(page: _PageBuilder) -> None:
    rng = page.random
    page.title("Invoice")
    page.field("Invoice No", f"INV-{rng.randint(10000, 99999)}")
    page.field("Invoice Date", _date(rng))
    page.field("Customer", rng.choice(_COMPANIES))
    page.field("Payment Terms", f"{rng.choice([15, 30, 45, 60])} days")
    page.heading("Items")
    rows = [["Item", "Qty", "Unit Price", "Amount"]]
    total = 0
    for item in rng.sample(_ITEMS, rng.randint(5, 10)):
        quantity, price = rng.randint(1, 40), rng.randint(150, 99999)
        total += quantity * price
        rows.append(
            [item, str(quantity), _money(price), _money(quantity * price)]
        )
    page.table(rows)
    page.heading("Summary")
    tax = total * 18 // 100
    page.field("Subtotal", _money(total))
    page.field("Tax (18%)", _money(tax))
    page.field("Total Due", _money(total + tax))
    page.body(LayoutTag.PARAGRAPH, " ".join(rng.sample(_INVOICE_NOTES, 2)))
    page.footer()


def _scientific(page: _PageBuilder) -> None:
    rng = page.random
    page.header("Proceedings of the Test Document Workshop")
    page.title(rng.choice(_PAPER_TITLES))
    sentences = rng.sample(_SCIENCE_SENTENCES, 8)
    page.heading("Method")
    page.body(
        LayoutTag.PARAGRAPH,
        " ".join(sentences[:3]).format(n=rng.randint(5, 90)),
    )
    page.body(LayoutTag.FORMULA, rng.choice(_FORMULAS), gap=16)
    page.body(
        LayoutTag.PARAGRAPH,
        " ".join(sentences[3:5]).format(n=rng.randint(5, 90)),
    )
    page.heading("Results")
    page.body(
        LayoutTag.CAPTION,
        f"Table {page.page}. Mean of {rng.randint(3, 9)} runs.",
        gap=8,
    )
    columns = rng.sample(
        ["Error", "Recall", "F1 score", "Time (s)", "Loss", "p < 0.05"], 4
    )
    rows = [["Sample", *columns]]
    for name in rng.sample(_SAMPLES, rng.randint(6, 10)):
        rows.append([name, *(f"{rng.uniform(0, 100):.2f}" for _ in columns)])
    page.table(rows)
    page.body(
        LayoutTag.PARAGRAPH,
        " ".join(sentences[5:]).format(n=rng.randint(5, 90)),
    )
    page.body(
        LayoutTag.FOOTNOTE, "* Values after the decimal point are rounded."
    )
    page.footer()


def _form(page: _PageBuilder) -> None:
    """Scanned and handwritten forms hold the same fields and are only drawn
    differently."""
    rng = page.random
    page.title(
        rng.choice(
            ["Registration Form", "Service Request Form", "Membership Form"]
        )
    )
    page.heading("Applicant")
    page.field(
        "Name", f"{rng.choice(_FIRST_NAMES)} {rng.choice(_LAST_NAMES)}", gap=16
    )
    page.field("Date of Birth", _date(rng, 1950, 2005), gap=16)
    page.field("Reference", f"REF-{rng.randint(100000, 999999)}", gap=16)
    page.field("City", rng.choice(_CITIES), gap=16)
    page.heading("Request")
    page.field("Department", rng.choice(_DEPARTMENTS), gap=16)
    page.field("Preferred Date", _date(rng), gap=16)
    page.field("Number of People", str(rng.randint(1, 12)), gap=16)
    page.field("Remarks", " ".join(rng.sample(_REMARKS, 3)), gap=16)
    page.heading("Declaration")
    page.body(LayoutTag.PARAGRAPH, rng.choice(_DECLARATIONS), gap=16)
    page.field("Signed On", _date(rng))
    page.footer()


_BUILDERS: dict[PageKind, Callable[[_PageBuilder], None]] = {
    PageKind.CONTRACT: _contract,
    PageKind.INVOICE: _invoice,
    PageKind.SCIENTIFIC: _scientific,
    PageKind.SCANNED_FORM: _form,
    PageKind.HANDWRITTEN_FORM: _form,
}


def _date(rng: Random, first_year: int = 2023, last_year: int = 2026) -> str:
    return (
        f"{rng.randint(1, 28):02}/{rng.randint(1, 12):02}/"
        f"{rng.randint(first_year, last_year)}"
    )


def _money(cents: int) -> str:
    return f"{cents // 100:,}.{cents % 100:02}"


# --- Words. All made up. ---

_CONTRACT_TOPICS = [
    "Scope of Services",
    "Fees and Payment",
    "Confidentiality",
    "Term and Termination",
    "Liability",
    "Intellectual Property",
    "Data Protection",
    "Governing Law",
    "Notices",
    "Force Majeure",
]
_CONTRACT_SENTENCES = [
    "The Supplier shall provide the services with reasonable skill and care.",
    (
        "The Customer shall pay each undisputed invoice within {n} days of "
        "receipt."
    ),
    "Either party may end this agreement by giving {n} days written notice.",
    "Neither party shall disclose confidential information to a third party.",
    (
        "The total liability of the Supplier shall not exceed the fees paid "
        "in one year."
    ),
    (
        "All rights in the deliverables pass to the Customer once payment is "
        "made in full."
    ),
    (
        "The parties shall first try to settle any dispute by good faith "
        "negotiation."
    ),
    (
        "A failure to enforce a term of this agreement is not a waiver of "
        "that term."
    ),
    (
        "The Supplier may not assign this agreement without the consent of "
        "the Customer."
    ),
    "Notices must be in writing and take effect {n} hours after they are sent.",
    (
        "The Supplier shall keep accurate records of all work done under this "
        "agreement."
    ),
    (
        "If any clause is found to be invalid, the remaining clauses stay in "
        "force."
    ),
    (
        "The Customer shall give the Supplier access to its premises during "
        "working hours."
    ),
    (
        "Interest on late payments accrues daily until the full amount has "
        "been received."
    ),
    "Changes to this agreement are valid only if both parties sign them.",
    "The Supplier shall insure the equipment against loss, theft and damage.",
    "Each party shall comply with the data protection laws that apply to it.",
    "This agreement replaces all earlier understandings between the parties.",
]
_CONTRACT_ITEMS = [
    "monthly reports on the progress of the work;",
    "copies of all licences and permits;",
    "a named contact for urgent questions;",
    "access to the test environment;",
    "a list of approved subcontractors;",
    "proof of insurance on request.",
]
_COMPANIES = [
    "Example Trading Ltd",
    "Sample & Sons Stores",
    "Placeholder Foods",
    "Test Case Textiles",
    "Demo Hardware Supply",
]
_ITEMS = [
    "Copper wire 2 mm",
    "Nuts & bolts, box",
    "Cable USB-A|USB-C",
    "Steel bracket",
    "LED panel 40 W",
    "Desk lamp",
    "Paper A4, 500 sheets",
    "Toner cartridge",
    "Office chair",
    "Whiteboard marker",
    "Hinge <40 mm",
    "Safety gloves",
    "Extension cord 5 m",
    "Packing tape",
]
_INVOICE_NOTES = [
    "Please quote the invoice number with your payment.",
    "Goods remain our property until they are paid for in full.",
    "Report any damage within seven days of delivery.",
    "Prices do not include delivery to remote areas.",
]
_PAPER_TITLES = [
    "Drying Rates of Thin Clay Films",
    "Noise in Low-Cost Light Sensors",
    "Heat Loss in Small Water Tanks",
    "Growth of Seedlings under LED Light",
]
_SCIENCE_SENTENCES = [
    "Each sample was measured {n} times under the same conditions.",
    "The temperature was held constant to within half a degree.",
    "We removed readings that were more than three deviations from the mean.",
    "The effect is small but appears in every group we tested.",
    "A linear model explains most of the variation in the data.",
    "Samples were stored in the dark for {n} hours before use.",
    "The control group shows no change over the same period.",
    "These results agree with the values predicted by the model.",
    "Repeating the test with a second instrument gave similar values.",
    "The largest source of error is the position of the sensor.",
    "We chose the order of the measurements at random.",
    "Further work should cover a wider range of humidity.",
]
_FORMULAS = [
    "E = m · c² + ½ · m · v²",
    "f(x) = a · x² + b · x + c",
    "q = k · A · (T1 - T2) / d",
    "s² = ((x1 - m)² + (x2 - m)²) / (n - 1)",
]
_SAMPLES = [
    f"{kind}-{number}"
    for kind in ("Clay", "Sand", "Silt", "Loam")
    for number in (1, 2, 3)
]
_FIRST_NAMES = ["Robin", "Alex", "Sam", "Kim", "Jo", "Max"]
_LAST_NAMES = ["Sample", "Tester", "Example", "Specimen", "Placeholder"]
_CITIES = ["Northfield", "Easton", "Westbridge", "Southport", "Midvale"]
_DEPARTMENTS = [
    "Repairs",
    "Billing",
    "Library",
    "Parks and Gardens",
    "Water Supply",
]
_REMARKS = [
    "Please call before you visit.",
    "The gate on the north side is locked.",
    "The meter was replaced last month.",
    "I have attached two photos.",
    "Mornings suit me best.",
    "The old form had a wrong address.",
]
_DECLARATIONS = [
    (
        "I confirm that the information given in this form is complete and "
        "correct."
    ),
    "I agree that my request may be shared with the department named above.",
]
