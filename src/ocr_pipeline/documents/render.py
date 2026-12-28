"""Counts and renders pages of PDFs and images. Runs in the child processes of
`RenderPool`.

Every child loads this file, so it imports only pypdfium2, Pillow and the
standard library.
One page is in memory at a time, and everything PDFium opens is closed again.
"""

import os
from contextlib import closing
from io import BytesIO
from typing import NamedTuple

import pypdfium2 as pdfium  # type: ignore[import-untyped]
import pypdfium2.raw as pdfium_c  # type: ignore[import-untyped]

# TIFF and WebP are imported here because Pillow would otherwise load all its
# plugins to find them.
from PIL import (
    Image,
    ImageOps,
    JpegImagePlugin,
    PngImagePlugin,
    TiffImagePlugin,
    WebPImagePlugin,
)

IMAGE_FORMATS = [
    plugin.format
    for plugin in (
        JpegImagePlugin.JpegImageFile,
        PngImagePlugin.PngImageFile,
        TiffImagePlugin.TiffImageFile,
        WebPImagePlugin.WebPImageFile,
    )
]

# Image files are taken as if they were scanned at this DPI.
IMAGE_DPI = 200

# The most memory one decoded image may take. Enough for A4 at 400 DPI in
# colour, or at 800 DPI in grey. JPEGs may be larger, because they can be
# decoded at a smaller size.
MAX_DECODED_BYTES = 64 * 1024 * 1024

# The worker holds up to 50 JPEGs at once. Normal pages are smaller than this,
# noisy scans are not.
MAX_JPEG_BYTES = 2 * 1024 * 1024
LOW_JPEG_QUALITY = 60

TOO_LARGE = "The image has too many pixels."


class UnreadableFile(Exception):
    """The file cannot be processed. The message is safe to show to the
    client."""


class RenderedPage(NamedTuple):
    jpeg: bytes
    width: int
    height: int


def load() -> None:
    """Does nothing. Calling it in a new child makes the child import this
    file."""


def count_pages(path: str) -> int:
    """Number of pages. A TIFF has one page per frame, any other image is one
    page."""
    if _is_pdf(path):
        with _open_pdf(path) as pdf:
            return len(pdf)
    with _open_image(path) as image:
        if not isinstance(image, TiffImagePlugin.TiffImageFile):
            return 1
        try:
            return image.n_frames
        except Exception as error:  # Pillow raises many types for damaged files
            raise UnreadableFile("The image is damaged.") from error


def render_page(
    path: str, file_page: int, dpi: int, max_side_px: int, jpeg_quality: int
) -> RenderedPage:
    """Render one page (from 1) as an RGB JPEG whose longest side is at most
    `max_side_px`."""
    if _is_pdf(path):
        return _render_pdf_page(path, file_page, dpi, max_side_px, jpeg_quality)
    return _render_image(path, file_page, dpi, max_side_px, jpeg_quality)


def _is_pdf(path: str) -> bool:
    """Look at the content, since file names can be wrong. PDFs may start with a
    few other bytes."""
    with open(path, "rb") as file:
        return b"%PDF-" in file.read(1024)


# --- PDF ---


def _open_pdf(path: str) -> pdfium.PdfDocument:
    """Open by path: PDFium then reads only the parts it needs, not the whole
    file.

    `PdfDocument(path)` does not tell a PDF without pages from a damaged one: it
    reads PDFium's last error, which is then left over from an earlier file.
    """
    document = pdfium_c.FPDF_LoadDocument(os.fsencode(path), None)
    if not document:
        if pdfium_c.FPDF_GetLastError() in (
            pdfium_c.FPDF_ERR_PASSWORD,
            pdfium_c.FPDF_ERR_SECURITY,
        ):
            raise UnreadableFile("The PDF is password protected.")
        raise UnreadableFile("The PDF is damaged.")
    pdf = pdfium.PdfDocument(document)
    if len(pdf) == 0:
        pdf.close()
        raise UnreadableFile("The PDF has no pages.")
    return pdf


def _render_pdf_page(
    path: str, file_page: int, dpi: int, max_side_px: int, jpeg_quality: int
) -> RenderedPage:
    with _open_pdf(path) as pdf:
        # Without this, the values in filled-in form fields are missing.
        pdf.init_forms()
        with closing(pdf[file_page - 1]) as page:
            # A PDF unit is 1/72 inch. PDFium rounds sizes up, so stay just
            # below the limit.
            scale = min(dpi / 72, (max_side_px - 0.01) / max(page.get_size()))
            # Four bytes per pixel, because Pillow can use that bitmap without
            # copying it.
            bitmap = page.render(
                scale=scale, rev_byteorder=True, prefer_bgrx=True
            )
            with closing(bitmap):
                return _to_jpeg(bitmap.to_pil(), jpeg_quality)


# --- Images ---


def _open_image(path: str) -> Image.Image:
    """Read the header only. Pillow decodes the pixels later, on first use."""
    try:
        return Image.open(path, formats=IMAGE_FORMATS)
    except Image.UnidentifiedImageError as error:
        raise UnreadableFile(
            "Unsupported file type. Send a PDF, or JPEG, PNG, TIFF or WebP "
            "images."
        ) from error
    except Image.DecompressionBombError as error:
        raise UnreadableFile(TOO_LARGE) from error
    except Exception as error:  # Pillow raises many types for damaged files
        raise UnreadableFile("The image is damaged.") from error


def _render_image(
    path: str, file_page: int, dpi: int, max_side_px: int, jpeg_quality: int
) -> RenderedPage:
    image, target = _decode_image(path, file_page, dpi, max_side_px)
    if target[0] < image.width or target[1] < image.height:
        image = image.resize(target, Image.Resampling.LANCZOS, reducing_gap=2.0)
    ImageOps.exif_transpose(image, in_place=True)
    return _to_jpeg(
        image if image.mode == "RGB" else image.convert("RGB"), jpeg_quality
    )


def _decode_image(
    path: str, file_page: int, dpi: int, max_side_px: int
) -> tuple[Image.Image, tuple[int, int]]:
    """The pixels as grey or RGB, and the size they should get.

    A function of its own, so that the original is freed before the page is
    scaled.
    """
    with _open_image(path) as source:
        if file_page > 1:
            source.seek(file_page - 1)
        scale = min(1, dpi / IMAGE_DPI, max_side_px / max(source.size))
        target = (
            max(1, int(source.width * scale)),
            max(1, int(source.height * scale)),
        )
        shrink = _shrink_while_decoding(source, target)
        if _decoded_bytes(source, shrink) > MAX_DECODED_BYTES:
            raise UnreadableFile(TOO_LARGE)
        if shrink > 1:
            source.draft(
                None, (source.width // shrink, source.height // shrink)
            )
        source.load()
        return _to_grey_or_rgb(source), target


def _shrink_while_decoding(image: Image.Image, target: tuple[int, int]) -> int:
    """JPEGs can be decoded at 1/2, 1/4 or 1/8 of their size, which saves time
    and memory.

    Do that if the result is still large enough, or if the full size needs too
    much memory.
    """
    shrink = 1
    if isinstance(image, JpegImagePlugin.JpegImageFile):
        while shrink < 8 and (
            min(image.width // target[0], image.height // target[1])
            >= shrink * 2
            or _decoded_bytes(image, shrink) > MAX_DECODED_BYTES
        ):
            shrink *= 2
    return shrink


def _decoded_bytes(image: Image.Image, shrink: int) -> int:
    """Memory needed to decode the image, worked out from its header."""
    pixels = image.width * image.height
    # Pillow stores grey as 1 byte per pixel and colour as 4. The other types
    # become colour.
    needed = pixels // shrink**2 * (1 if image.mode in ("1", "L") else 4)
    if (
        isinstance(image, JpegImagePlugin.JpegImageFile)
        and "progressive" in image.info
    ):
        # The decoder also holds the whole image at full size, as 2-byte numbers
        # per component.
        sampling = [h * v for _, h, v, _ in image.layer]
        needed += 2 * pixels * sum(sampling) // max(sampling)
    return needed


def _to_grey_or_rgb(image: Image.Image) -> Image.Image:
    if image.has_transparency_data:
        image = image.convert("RGBA")
        page = Image.new("RGB", image.size, "white")
        page.paste(image, mask=image)
        page.info = image.info  # keeps the EXIF orientation
        return page
    # convert("L") alone would turn everything above 255 white.
    if image.mode.startswith("I;16"):
        return (
            image.convert("I")
            .point(lambda value: value * (1 / 256))
            .convert("L")
        )
    if image.mode == "1":
        return image.convert("L")
    return image if image.mode in ("L", "RGB") else image.convert("RGB")


def _to_jpeg(image: Image.Image, quality: int) -> RenderedPage:
    """Lower the quality, and then the size, until the JPEG fits into
    MAX_JPEG_BYTES."""
    jpeg = _encode(image, quality)
    if len(jpeg) > MAX_JPEG_BYTES:
        quality = min(quality, LOW_JPEG_QUALITY)
        jpeg = _encode(image, quality)
    while len(jpeg) > MAX_JPEG_BYTES:
        smaller = (max(1, image.width * 3 // 4), max(1, image.height * 3 // 4))
        image = image.resize(smaller, Image.Resampling.LANCZOS)
        jpeg = _encode(image, quality)
    return RenderedPage(jpeg, image.width, image.height)


def _encode(image: Image.Image, quality: int) -> bytes:
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=quality)
    return buffer.getvalue()
