"""Draws the generated test documents from their ground truth, as PDFs or sets
of images."""

import io
from pathlib import Path
from random import Random

import pypdfium2 as pdfium  # type: ignore[import-untyped]
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.utils import ImageReader  # type: ignore[import-untyped]
from reportlab.pdfgen.canvas import Canvas  # type: ignore[import-untyped]

from ocr_pipeline.schemas import Block, LayoutTag, PageResult
from ocr_pipeline.testdocs.truth import (
    CHAR_WIDTH_EM,
    LINE_HEIGHT_EM,
    TABLE_ROW_HEIGHT,
    TEXT_PADDING,
    DocSpec,
    PageKind,
    font_px,
    page_kind,
    table_rows,
    truth_page,
    wrap_text,
)

# Image files are halved for layout, which gives the 100 DPI of the truth.
IMAGE_DPI = 200
_POINTS = 72 / 100  # one truth pixel in PDF points
_IMAGE_SCALE = IMAGE_DPI / 100
# A hair under 827 x 1169 pixels, so rounding up never adds a pixel.
_PAGE_SIZE = (595.4, 841.6)
_BASELINE_EM = 0.95  # from the top of a line
_INK = 40  # dark grey, out of 255
_FONTS = {LayoutTag.TITLE: "Courier-Bold", LayoutTag.HEADING: "Courier-Bold"}


def write_pdf(spec: DocSpec, path: Path) -> None:
    if spec.heavy:
        _write_heavy_pdf(spec, path)
        return
    canvas = Canvas(str(path), pagesize=_PAGE_SIZE, invariant=1)
    for number in range(1, spec.pages + 1):
        page = truth_page(spec, number)
        if _is_image(spec, number):
            jpeg = _jpeg(_page_image(spec, page), quality=75)
            canvas.drawImage(ImageReader(io.BytesIO(jpeg)), 0, 0, *_PAGE_SIZE)
        else:
            _draw_page(canvas, page, handwritten=False)
        canvas.showPage()
    canvas.save()


def write_images(spec: DocSpec, folder: Path) -> list[Path]:
    """One PNG per page, named so that the mock models recognise each of
    them."""
    paths = []
    for number in range(1, spec.pages + 1):
        path = folder / spec.image(number).file_name
        image = _page_image(spec, truth_page(spec, number))
        image.save(path, dpi=(IMAGE_DPI, IMAGE_DPI))
        paths.append(path)
    return paths


def _is_image(spec: DocSpec, page: int) -> bool:
    return page_kind(spec.seed, page) in (
        PageKind.SCANNED_FORM,
        PageKind.HANDWRITTEN_FORM,
    )


# --- Digital pages ---


def _draw_page(canvas: Canvas, page: PageResult, handwritten: bool) -> None:
    for block in page.blocks:
        if block.layout_tag == LayoutTag.TABLE:
            _draw_table(canvas, block)
            continue
        canvas.setFont(
            _FONTS.get(LayoutTag(block.layout_tag), "Courier"),
            font_px(block.layout_tag) * _POINTS,
        )
        for x, y, line in _lines(block):
            printed = (
                line[: _printed_length(block, line)] if handwritten else line
            )
            _draw_string(canvas, x, y, printed)


def _lines(block: Block) -> list[tuple[float, float, str]]:
    """Left edge, baseline and text of each line, in truth pixels."""
    assert block.bbox is not None and block.text is not None
    x, y, width, _ = block.bbox
    size = font_px(block.layout_tag)
    # The box is as wide as its longest line. Half a character more keeps
    # rounding from moving a word to the next line.
    text_width = width - 2 * TEXT_PADDING + size * CHAR_WIDTH_EM / 2
    lines = wrap_text(block.text, block.layout_tag, text_width)
    return [
        (
            x + TEXT_PADDING,
            y + (index * LINE_HEIGHT_EM + _BASELINE_EM) * size,
            line,
        )
        for index, line in enumerate(lines)
    ]


def _draw_string(canvas: Canvas, x: float, baseline: float, text: str) -> None:
    canvas.drawString(x * _POINTS, _PAGE_SIZE[1] - baseline * _POINTS, text)


def _draw_table(canvas: Canvas, block: Block) -> None:
    assert block.bbox is not None and block.text is not None
    left, top, width, _ = block.bbox
    rows = table_rows(block.text)
    size = font_px(LayoutTag.TABLE)
    # Columns share the width in proportion to their longest cell plus some
    # padding.
    lengths = [max(map(len, column)) + 2 for column in zip(*rows, strict=True)]
    edges = [left]
    for length in lengths:
        edges.append(edges[-1] + width * length / sum(lengths))
    canvas.setLineWidth(0.5)
    canvas.grid(
        [edge * _POINTS for edge in edges],
        [
            _PAGE_SIZE[1] - (top + index * TABLE_ROW_HEIGHT) * _POINTS
            for index in range(len(rows) + 1)
        ],
    )
    for index, row in enumerate(rows):
        canvas.setFont(
            "Courier-Bold" if index == 0 else "Courier", size * _POINTS
        )
        baseline = (
            top + index * TABLE_ROW_HEIGHT + TABLE_ROW_HEIGHT / 2 + size * 0.3
        )
        for edge, cell in zip(edges, row, strict=False):
            _draw_string(canvas, edge + size * CHAR_WIDTH_EM, baseline, cell)


# --- Image pages ---


def _page_image(spec: DocSpec, page: PageResult) -> Image.Image:
    """The page at 200 DPI, in grey."""
    kind = page_kind(spec.seed, page.page_num)
    handwritten = kind == PageKind.HANDWRITTEN_FORM
    buffer = io.BytesIO()
    canvas = Canvas(buffer, pagesize=_PAGE_SIZE, invariant=1)
    _draw_page(canvas, page, handwritten)
    canvas.showPage()
    canvas.save()
    with pdfium.PdfDocument(buffer.getvalue()) as document:
        bitmap = document[0].render(scale=IMAGE_DPI / 72, grayscale=True)
        # convert() copies, so the bitmap can go.
        image = bitmap.to_pil().convert("L")
    rng = Random(f"draw-{spec.seed}-{page.page_num}")
    if handwritten:
        _write_by_hand(image, page, rng)
    if kind in (PageKind.HANDWRITTEN_FORM, PageKind.SCANNED_FORM):
        image = _scan_marks(image, rng)
    return image


def _printed_length(block: Block, line: str) -> int:
    """How much of a line on a handwritten form is printed: a field's label, or
    all of it."""
    if block.layout_tag != LayoutTag.PARAGRAPH:
        return len(line)
    label, separator, _ = line.partition(": ")
    return len(label + separator) if separator else 0


def _write_by_hand(image: Image.Image, page: PageResult, rng: Random) -> None:
    """Imitate handwriting: Pillow's built-in font, each letter moved, resized
    and rotated.

    A real handwriting font would have to be downloaded, which this project
    avoids. The mock models do not read the image, so this only has to look
    right to a person.
    """
    for block in page.blocks:
        size = font_px(block.layout_tag) * _IMAGE_SCALE
        cell = size * CHAR_WIDTH_EM
        for x, baseline, line in _lines(block):
            for index in range(_printed_length(block, line), len(line)):
                if line[index] == " ":
                    continue
                font = ImageFont.load_default(size * rng.uniform(0.9, 1.05))
                letter = Image.new("L", (int(size * 1.6), int(size * 1.6)), 0)
                middle = letter.width / 2
                ImageDraw.Draw(letter).text(
                    (middle, middle + size * 0.3),
                    line[index],
                    fill=255,
                    font=font,
                    anchor="ms",
                )
                letter = letter.rotate(
                    rng.uniform(-10, 10), Image.Resampling.BICUBIC
                )
                center_x = (
                    x * _IMAGE_SCALE + (index + 0.5) * cell + rng.uniform(-1, 1)
                )
                center_y = (
                    baseline * _IMAGE_SCALE
                    - size * 0.3
                    + rng.uniform(-1.5, 1.5)
                )
                corner = (int(center_x - middle), int(center_y - middle))
                image.paste(_INK, corner, letter)


def _scan_marks(image: Image.Image, rng: Random) -> Image.Image:
    """Soft edges, grey paper and a few specks."""
    image = image.filter(ImageFilter.GaussianBlur(0.7)).point(
        lambda value: value * 0.95
    )
    draw = ImageDraw.Draw(image)
    for _ in range(150):
        x, y = rng.randrange(image.width), rng.randrange(image.height)
        draw.ellipse(
            (x, y, x + rng.randint(0, 2), y + rng.randint(0, 2)), fill=170
        )
    return image


def _jpeg(image: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()


# --- Heavy documents, for the memory test ---


def _write_heavy_pdf(spec: DocSpec, path: Path) -> None:
    """Every page is a noisy scan of about 1 MB.

    reportlab keeps the whole file in memory until the end, so this writes the
    few PDF objects itself, one page at a time.
    """
    page_ids = [3 + 3 * index for index in range(spec.pages)]
    offsets: list[int] = []
    width, height = _PAGE_SIZE
    with path.open("wb") as file:

        def write_object(body: bytes) -> None:
            offsets.append(file.tell())
            file.write(b"%d 0 obj\n%s\nendobj\n" % (len(offsets), body))

        def stream(entries: str, data: bytes) -> bytes:
            return (
                f"<< {entries} /Length {len(data)} >>\nstream\n".encode()
                + data
                + b"\nendstream"
            )

        file.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        write_object(b"<< /Type /Catalog /Pages 2 0 R >>")
        kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)
        write_object(
            f"<< /Type /Pages /Count {spec.pages} /Kids [{kids}] >>".encode()
        )
        for index, page_id in enumerate(page_ids):
            image = _page_image(spec, truth_page(spec, index + 1))
            noise = Random(f"noise-{spec.seed}-{index}").randbytes(
                image.width * image.height
            )
            image = Image.blend(
                image, Image.frombytes("L", image.size, noise), 0.2
            )
            write_object(
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {width} "
                f"{height}] /Resources << /XObject << /Scan {page_id + 2} 0 R "
                ">> >> "
                f"/Contents {page_id + 1} 0 R >>".encode()
            )
            write_object(
                stream("", f"{width} 0 0 {height} 0 0 cm /Scan Do".encode())
            )
            write_object(
                stream(
                    f"/Type /XObject /Subtype /Image /Width {image.width} "
                    f"/Height {image.height} /ColorSpace /DeviceGray "
                    "/BitsPerComponent 8 /Filter /DCTDecode",
                    _jpeg(image, quality=75),
                )
            )
        table_start = file.tell()
        file.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(offsets) + 1))
        file.writelines(b"%010d 00000 n \n" % offset for offset in offsets)
        file.write(
            b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
            % (len(offsets) + 1, table_start)
        )
