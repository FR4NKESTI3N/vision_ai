import importlib.util
import os
import subprocess
import sys
import tracemalloc
from collections import Counter
from itertools import pairwise

import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw

from ocr_pipeline.schemas import LayoutTag
from ocr_pipeline.testdocs import __main__ as command
from ocr_pipeline.testdocs.draw import write_images, write_pdf
from ocr_pipeline.testdocs.truth import (
    PAGE_HEIGHT,
    PAGE_WIDTH,
    DocSpec,
    PageKind,
    page_kind,
    parse_name,
    table_html,
    table_rows,
    truth_document,
    truth_page,
)

DIGITAL = {PageKind.CONTRACT, PageKind.INVOICE, PageKind.SCIENTIFIC}


def one_line(text):
    return " ".join(text.split())


def plain_text(block):
    if block.layout_tag == LayoutTag.TABLE:
        return " ".join(cell for row in table_rows(block.text) for cell in row)
    return one_line(block.text)


# --- Names ---


def test_names_round_trip():
    assert parse_name("testdoc-s7-20p.pdf") == DocSpec(7, 20)
    assert parse_name("testdoc-s7-20p-page3.png") == DocSpec(
        7, 20, image_page=3
    )
    assert parse_name("testdoc-s1-100p-heavy.pdf") == DocSpec(
        1, 100, heavy=True
    )
    for name in (
        "testdoc-s7-20p.pdf",
        "testdoc-s7-20p-page3.png",
        "testdoc-s1-100p-heavy.pdf",
    ):
        assert parse_name(name).file_name == name


@pytest.mark.parametrize(
    "name",
    [
        "report.pdf",
        "testdoc-s7-20p.png",
        "testdoc-s7-20p-page3.pdf",
        "testdoc-s7-20p-page21.png",
        "testdoc-s7-20p-page0.png",
        "testdoc-s7-0p.pdf",
        "my-testdoc-s7-20p.pdf",
        "testdoc-s7-20p.pdf\n",
        "",
    ],
)
def test_other_names_are_not_ours(name):
    assert parse_name(name) is None


# --- Truth ---


def test_truth_is_the_same_in_another_process():
    spec = DocSpec(7, 10)
    code = (
        "import sys\n"
        "from ocr_pipeline.testdocs.truth import *\n"
        "print(truth_document(DocSpec(7, 10)).model_dump_json())\n"
        "assert not {'reportlab', 'PIL', 'pypdfium2'} & set(sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONHASHSEED": "1", "PYTHONIOENCODING": "utf-8"},
        check=True,
    )
    assert result.stdout.strip() == truth_document(spec).model_dump_json()


def test_pages_and_seeds_differ():
    texts = {
        truth_page(DocSpec(seed, 20), page).model_dump_json()
        for seed in range(5)
        for page in range(1, 21)
    }
    assert len(texts) == 100


def test_page_kinds_have_equal_shares():
    kinds = Counter(page_kind(3, page) for page in range(1, 21))
    assert kinds == dict.fromkeys(PageKind, 4)


def test_an_image_has_the_truth_of_its_page_in_the_document():
    document = DocSpec(7, 20)
    assert truth_page(document.image(3), 1) == truth_page(document, 3)
    with pytest.raises(ValueError):
        truth_page(document.image(3), 2)
    with pytest.raises(ValueError):
        truth_page(document, 21)


def test_boxes_are_on_the_page_and_do_not_overlap():
    for seed in range(40):
        for page in truth_document(DocSpec(seed, 20)).pages:
            boxes = [block.bbox for block in page.blocks]
            for x, y, width, height in boxes:
                assert x >= 0 and y >= 0 and width > 0 and height > 0
                assert x + width <= PAGE_WIDTH and y + height <= PAGE_HEIGHT
            for upper, lower in pairwise(boxes):
                assert upper[1] + upper[3] <= lower[1]


def test_what_each_kind_contains():
    pages = {
        page_kind(0, number): truth_page(DocSpec(0, 5), number)
        for number in range(1, 6)
    }
    tags = {
        kind: {block.layout_tag for block in page.blocks}
        for kind, page in pages.items()
    }
    assert LayoutTag.TABLE in tags[PageKind.INVOICE]
    assert {LayoutTag.TABLE, LayoutTag.FORMULA} <= tags[PageKind.SCIENTIFIC]
    for kind, page in pages.items():
        assert bool(page.key_values) == (
            kind not in (PageKind.CONTRACT, PageKind.SCIENTIFIC)
        )
        texts = [block.text for block in page.blocks]
        for pair in page.key_values:
            assert f"{pair.key}: {pair.value}" in texts


def test_parents_match_the_pipelines_rule():
    if importlib.util.find_spec("ocr_pipeline.documents.assemble") is None:
        pytest.skip("documents/assemble.py does not exist yet")
    from ocr_pipeline.documents.assemble import assign_parents

    for seed in range(10):
        for page in truth_document(DocSpec(seed, 20)).pages:
            assert any(block.parent for block in page.blocks)
            without = [
                block.model_copy(update={"parent": None})
                for block in page.blocks
            ]
            assert assign_parents(without) == page.blocks


def test_table_html_round_trip():
    rows = [["a", "b & c"], ["<td>", "x|y"]]
    assert table_html(rows) == (
        "<table><tr><td>a</td><td>b &amp; c</td></tr>"
        "<tr><td>&lt;td&gt;</td><td>x|y</td></tr></table>"
    )
    assert table_rows(table_html(rows)) == rows


# --- Drawing ---


def ink_outside_boxes(image, page):
    """Dark pixels that belong to no block. Scan specks are lighter than
    this."""
    scale = image.width / PAGE_WIDTH
    image = image.convert("L")
    draw = ImageDraw.Draw(image)
    for block in page.blocks:
        x, y, width, height = block.bbox
        # One truth pixel of slack, for table lines and soft edges.
        draw.rectangle(
            [
                (v * scale)
                for v in (x - 1, y - 1, x + width + 1, y + height + 1)
            ],
            fill=255,
        )
    return int((np.asarray(image) < 130).sum())


@pytest.mark.parametrize("seed", [1, 2])
def test_pdf_shows_the_truth(tmp_path, seed):
    spec = DocSpec(seed, 10)
    path = tmp_path / spec.file_name
    write_pdf(spec, path)
    with pdfium.PdfDocument(path) as document:
        assert len(document) == 10
        for number in range(1, 11):
            truth = truth_page(spec, number)
            pdf_page = document[number - 1]
            image = pdf_page.render(scale=100 / 72).to_pil()
            assert image.size == (PAGE_WIDTH, PAGE_HEIGHT)
            assert pdf_page.render(scale=200 / 72).to_pil().size == (1654, 2338)
            # Something was drawn.
            assert np.asarray(image.convert("L")).min() < 100
            assert ink_outside_boxes(image, truth) == 0

            text_page = pdf_page.get_textpage()
            drawn = one_line(text_page.get_text_range())
            if page_kind(seed, number) not in DIGITAL:
                assert drawn == ""
                continue
            assert drawn == " ".join(
                plain_text(block) for block in truth.blocks
            )
            height = pdf_page.get_height()
            for block in truth.blocks:
                x, y, w, h = (value * 0.72 for value in block.bbox)
                inside = text_page.get_text_bounded(
                    x, height - y - h, x + w, height - y
                )
                assert one_line(inside) == plain_text(block)


def test_every_kind_as_an_image(tmp_path):
    spec = DocSpec(4, 5)
    paths = write_images(spec, tmp_path)
    assert [path.name for path in paths] == [
        f"testdoc-s4-5p-page{n}.png" for n in range(1, 6)
    ]
    for number, path in enumerate(paths, start=1):
        with Image.open(path) as image:
            assert image.size == (1654, 2338)
            truth = truth_page(spec, number)
            assert ink_outside_boxes(image, truth) == 0
            # Every block has ink in its box.
            pixels = np.asarray(image.convert("L"))
            for block in truth.blocks:
                x, y, w, h = (int(value * 2) for value in block.bbox)
                assert pixels[y : y + h, x : x + w].min() < 130


def test_drawing_is_repeatable(tmp_path):
    spec = DocSpec(3, 5)
    write_pdf(spec, tmp_path / "a.pdf")
    write_pdf(spec, tmp_path / "b.pdf")
    assert (tmp_path / "a.pdf").read_bytes() == (
        tmp_path / "b.pdf"
    ).read_bytes()


def test_heavy_pdf_is_large_and_written_page_by_page(tmp_path):
    def write(pages):
        path = tmp_path / f"testdoc-s1-{pages}p-heavy.pdf"
        tracemalloc.start()
        try:
            write_pdf(parse_name(path.name), path)
            return path, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    _, small_peak = write(2)
    path, large_peak = write(10)
    assert large_peak - small_peak < 2_000_000
    assert 9_000_000 < path.stat().st_size < 12_000_000
    with pdfium.PdfDocument(path) as document:
        assert len(document) == 10
        for number in (1, 10):
            image = document[number - 1].render(scale=100 / 72).to_pil()
            assert image.size == (PAGE_WIDTH, PAGE_HEIGHT)
            assert np.asarray(image.convert("L")).std() > 5


def test_command_writes_files_and_truth(tmp_path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["x", "--out", str(tmp_path), "--count", "2", "--pages", "3"],
    )
    command.main()
    monkeypatch.setattr(
        sys, "argv", ["x", "--out", str(tmp_path), "--pages", "2", "--images"]
    )
    command.main()
    names = {str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*.*")}
    assert names == {
        "testdoc-s1-3p.pdf",
        "testdoc-s1-3p.json",
        "testdoc-s2-3p.pdf",
        "testdoc-s2-3p.json",
        "testdoc-s1-2p.json",
        "testdoc-s1-2p/testdoc-s1-2p-page1.png",
        "testdoc-s1-2p/testdoc-s1-2p-page2.png",
    }
    saved = (tmp_path / "testdoc-s2-3p.json").read_text(encoding="utf-8")
    assert type(truth_document(DocSpec(2, 3))).model_validate_json(
        saved
    ) == truth_document(DocSpec(2, 3))
