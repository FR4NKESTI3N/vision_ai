"""render.py is tested in this process, RenderPool with real child processes."""

import asyncio
import io
import os
import pickle
import signal
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import psutil
import pytest
import pytest_asyncio
from PIL import Image, ImageDraw
from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.pdfgen.canvas import Canvas

from ocr_pipeline.config import RenderSettings
from ocr_pipeline.documents import render
from ocr_pipeline.documents.render import (
    RenderedPage,
    UnreadableFile,
    count_pages,
    render_page,
)
from ocr_pipeline.documents.render_pool import RenderFailed, RenderPool

A4 = (595.276, 841.89)
MAX_SIDE = 3000


def write_pdf(
    path: Path,
    pages: int = 1,
    size: tuple[float, float] = A4,
    password: str | None = None,
) -> str:
    encrypt = StandardEncryption(password) if password else None
    canvas = Canvas(str(path), pagesize=size, encrypt=encrypt)
    for number in range(1, pages + 1):
        # Page n is empty except for a black square, n squares from the left.
        canvas.rect(number * 50, size[1] / 2, 50, 50, fill=1)
        canvas.showPage()
    canvas.save()
    return str(path)


def render_it(
    path: str | Path, page: int = 1, dpi: int = 200, side: int = MAX_SIDE
) -> Image.Image:
    result = render_page(str(path), page, dpi, side, 85)
    image = Image.open(io.BytesIO(result.jpeg))
    assert (image.format, image.mode) == ("JPEG", "RGB")
    assert image.size == (result.width, result.height)
    return image


def is_near(
    image: Image.Image, at: tuple[int, int], color: tuple[int, int, int]
) -> bool:
    pixel = image.getpixel(at)
    assert isinstance(pixel, tuple)
    return all(abs(a - b) < 12 for a, b in zip(pixel, color, strict=True))


# --- PDF ---


def test_pdf_pages_are_counted_and_rendered_one_by_one(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf", pages=3)
    assert count_pages(path) == 3
    for page in (1, 2, 3):
        image = render_it(path, page, dpi=72)
        assert is_near(image, (page * 50 + 25, 400), (0, 0, 0))
        assert is_near(image, (page * 50 + 75, 400), (255, 255, 255))


def test_pdf_size_follows_the_dpi(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf")
    assert render_it(path, dpi=100).size == (827, 1170)
    assert render_it(path, dpi=200).size == (1654, 2339)


@pytest.mark.parametrize("size", [(14400, 7200), (7200, 14400), (1114, 700)])
def test_a_giant_pdf_page_is_rendered_smaller(
    tmp_path: Path, size: tuple[float, float]
) -> None:
    image = render_it(write_pdf(tmp_path / "big.pdf", size=size))
    assert max(image.size) == MAX_SIDE
    assert image.width / image.height == pytest.approx(
        size[0] / size[1], rel=0.01
    )


def test_values_in_form_fields_are_rendered(tmp_path: Path) -> None:
    path = tmp_path / "form.pdf"
    canvas = Canvas(str(path), pagesize=A4)
    canvas.drawString(10, 10, "form")
    canvas.acroForm.textfield(
        value="HELLO", x=100, y=600, width=300, height=40, borderWidth=0
    )
    canvas.showPage()
    canvas.save()
    field = render_it(path, dpi=72).convert("L").crop((102, 204, 398, 240))
    assert field.getextrema()[0] < 100, (
        "no dark pixels, so the value is missing"
    )


def test_file_names_do_not_matter(tmp_path: Path) -> None:
    pdf = Path(write_pdf(tmp_path / "a.pdf", pages=2)).rename(
        tmp_path / "ü scan.jpg"
    )
    assert count_pages(str(pdf)) == 2


# --- Files that cannot be read ---


def pdf_without_pages() -> bytes:
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[]/Count 0>>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    table = b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    return out + (
        b"xref\n0 3\n0000000000 65535 f \n%strailer\n<</Size 3/Root 1 0 R>>\n"
        b"startxref\n%d\n%%%%EOF" % (table, len(out))
    )


def damaged_pdf(path: Path) -> None:
    write_pdf(path, pages=3)
    path.write_bytes(path.read_bytes()[:400])


def damaged_png(path: Path) -> None:
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 50)


UNREADABLE: dict[str, tuple[Callable[[Path], object], str]] = {
    "encrypted": (lambda p: write_pdf(p, password="secret"), "password"),
    "damaged pdf": (damaged_pdf, "damaged"),
    "no pages": (lambda p: p.write_bytes(pdf_without_pages()), "no pages"),
    "text": (lambda p: p.write_text("hello"), "Unsupported"),
    "empty": (lambda p: p.write_bytes(b""), "Unsupported"),
    "gif": (lambda p: Image.new("L", (9, 9)).save(p, "GIF"), "Unsupported"),
}


@pytest.mark.parametrize("kind", UNREADABLE)
def test_unreadable_files_say_why(tmp_path: Path, kind: str) -> None:
    write, words = UNREADABLE[kind]
    path = tmp_path / "upload"
    write(path)
    with pytest.raises(UnreadableFile, match=words) as caught:
        count_pages(str(path))
    assert str(tmp_path) not in str(caught.value)
    copy = pickle.loads(pickle.dumps(caught.value))
    assert (type(copy), str(copy)) == (UnreadableFile, str(caught.value))


def test_a_damaged_image_is_unreadable(tmp_path: Path) -> None:
    damaged_png(tmp_path / "a.png")
    with pytest.raises(UnreadableFile):
        count_pages(str(tmp_path / "a.png"))


# --- Images ---


def test_images_keep_their_size_for_the_vlm_and_shrink_for_layout(
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.png"
    Image.new("RGB", (1000, 600), (200, 30, 30)).save(path)
    assert count_pages(str(path)) == 1
    assert render_it(path, dpi=200).size == (1000, 600)
    assert render_it(path, dpi=400).size == (1000, 600)
    image = render_it(path, dpi=100)
    assert image.size == (500, 300)
    assert is_near(image, (250, 150), (200, 30, 30))


@pytest.mark.parametrize("name", ["a.png", "a.jpg", "a.tif", "a.webp"])
def test_large_images_are_capped(tmp_path: Path, name: str) -> None:
    Image.new("RGB", (2000, 1000), (10, 120, 10)).save(tmp_path / name)
    image = render_it(tmp_path / name, side=500)
    assert image.size == (500, 250)
    assert is_near(image, (100, 100), (10, 120, 10))


MODES = {
    # mode: (color in that mode, expected RGB)
    "1": (1, (255, 255, 255)),
    "L": (100, (100, 100, 100)),
    "I;16": (100 * 256, (100, 100, 100)),
    "LA": ((0, 0), (255, 255, 255)),
    "RGBA": ((200, 0, 0, 0), (255, 255, 255)),
    "CMYK": ((0, 255, 255, 0), (255, 0, 0)),
}


@pytest.mark.parametrize("dpi", [200, 100])
@pytest.mark.parametrize("mode", MODES)
def test_every_pixel_format_becomes_rgb(
    tmp_path: Path, mode: str, dpi: int
) -> None:
    color, expected = MODES[mode]
    path = tmp_path / "a.tif"
    Image.new(mode, (80, 40), color).save(path)
    with Image.open(path) as written:
        assert written.mode == mode
    assert is_near(render_it(path, dpi=dpi), (10, 10), expected)


@pytest.mark.parametrize("transparent", [True, False])
def test_palette_images(tmp_path: Path, transparent: bool) -> None:
    image = Image.new("P", (80, 40), 1)
    image.putpalette([0, 0, 0, 0, 0, 200])
    image.save(
        tmp_path / "a.png", **({"transparency": 1} if transparent else {})
    )
    expected = (255, 255, 255) if transparent else (0, 0, 200)
    assert is_near(render_it(tmp_path / "a.png"), (10, 10), expected)


@pytest.mark.parametrize(
    ("name", "mode"),
    [
        ("a.jpg", "RGB"),
        ("a.png", "RGB"),
        ("a.png", "RGBA"),
        ("a.tif", "RGB"),
        ("a.webp", "RGB"),
    ],
)
@pytest.mark.parametrize("dpi", [200, 100])
def test_photos_are_turned_upright(
    tmp_path: Path, name: str, mode: str, dpi: int
) -> None:
    image = Image.new(mode, (400, 200), "white")
    ImageDraw.Draw(image).rectangle((0, 0, 99, 199), fill="black")  # left edge
    exif = Image.Exif()
    # Turn by 90 degrees clockwise: the left edge becomes the top.
    exif[0x0112] = 6
    image.save(tmp_path / name, exif=exif)
    upright = render_it(tmp_path / name, dpi=dpi)
    assert upright.size == (200 * dpi // 200, 400 * dpi // 200)
    assert is_near(upright, (upright.width // 2, 10), (0, 0, 0))
    assert is_near(
        upright, (upright.width // 2, upright.height - 10), (255, 255, 255)
    )


def test_tiff_frames_are_pages(tmp_path: Path) -> None:
    path = tmp_path / "a.tif"
    colors = [(250, 0, 0), (0, 250, 0), (0, 0, 250)]
    frames = [
        Image.new("RGB", (100 * n, 50), color)
        for n, color in enumerate(colors, 1)
    ]
    frames[0].save(
        path, save_all=True, append_images=frames[1:], compression="tiff_lzw"
    )
    assert count_pages(str(path)) == 3
    for number, color in enumerate(colors, 1):
        image = render_it(path, page=number)
        assert image.size == (100 * number, 50)
        assert is_near(image, (20, 20), color)


# --- Images that need too much memory ---


def test_an_image_with_too_many_pixels_is_refused_before_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 100 KB on disk, 144 MB decoded.
    Image.new("RGB", (6000, 6000)).save(tmp_path / "a.png")

    def load(self: Image.Image) -> None:
        raise AssertionError("the image was decoded")

    monkeypatch.setattr("PIL.ImageFile.ImageFile.load", load)
    with pytest.raises(UnreadableFile, match="too many pixels"):
        render_page(str(tmp_path / "a.png"), 1, 200, MAX_SIDE, 85)


def test_a_bomb_is_refused_when_counting(tmp_path: Path) -> None:
    Image.new("1", (20000, 20000)).save(tmp_path / "a.png")
    with pytest.raises(UnreadableFile, match="too many pixels"):
        count_pages(str(tmp_path / "a.png"))


@pytest.mark.parametrize("progressive", [False, True])
def test_large_jpegs_are_decoded_smaller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, progressive: bool
) -> None:
    # 5000 x 4000 needs 80 MB, over the limit, and is less than twice the
    # largest side allowed.
    path = tmp_path / "a.jpg"
    Image.new("RGB", (5000, 4000), (10, 120, 10)).save(
        path, progressive=progressive
    )
    limit = render.MAX_DECODED_BYTES + (40_000_000 if progressive else 0)
    monkeypatch.setattr(render, "MAX_DECODED_BYTES", limit)
    image = render_it(path)
    assert image.size == (2500, 2000)
    assert is_near(image, (100, 100), (10, 120, 10))


def test_a_huge_progressive_jpeg_is_refused(tmp_path: Path) -> None:
    Image.new("L", (9000, 9000)).save(tmp_path / "a.jpg", progressive=True)
    with pytest.raises(UnreadableFile, match="too many pixels"):
        render_page(str(tmp_path / "a.jpg"), 1, 200, MAX_SIDE, 85)


# --- Size of the JPEG ---


def noise(width: int, height: int) -> Image.Image:
    return Image.effect_noise((width, height), 90).convert("RGB")


@pytest.mark.parametrize(
    ("size", "sent_size"),
    [((1900, 1900), (1900, 1900)), ((3000, 2400), None)],
    ids=["lower quality is enough", "also needs a smaller size"],
)
@pytest.mark.parametrize("kind", ["png", "pdf"])
def test_noisy_pages_stay_under_the_limit(
    tmp_path: Path,
    kind: str,
    size: tuple[int, int],
    sent_size: tuple[int, int] | None,
) -> None:
    path = tmp_path / f"a.{kind}"
    noise(*size).save(path, resolution=200)
    result = render_page(str(path), 1, 200, MAX_SIDE, 85)
    assert len(result.jpeg) <= render.MAX_JPEG_BYTES
    sent = Image.open(io.BytesIO(result.jpeg))
    assert sent.size == (result.width, result.height)
    if sent_size:
        assert sent.size == pytest.approx(sent_size, abs=1)
    else:
        assert sent.width < size[0]
    assert sent.width / sent.height == pytest.approx(
        size[0] / size[1], rel=0.01
    )


def test_an_ordinary_page_keeps_its_quality(tmp_path: Path) -> None:
    path = write_pdf(tmp_path / "a.pdf")
    high, low = (
        render_page(path, 1, 200, MAX_SIDE, quality) for quality in (85, 60)
    )
    assert len(high.jpeg) > len(low.jpeg)


# --- Pool ---


@pytest_asyncio.fixture
async def make_pool() -> AsyncIterator[Callable[..., RenderPool]]:
    pools: list[RenderPool] = []

    def make(processes: int = 1, timeout_s: float = 30) -> RenderPool:
        settings = RenderSettings(
            processes=processes,
            count_timeout_s=timeout_s,
            page_timeout_s=timeout_s,
        )
        pools.append(RenderPool(settings, MAX_SIDE))
        return pools[-1]

    yield make
    for pool in pools:
        await pool.close()


@pytest.fixture
def hanging_file(tmp_path: Path) -> str:
    """Opening a named pipe that nobody writes to never returns."""
    path = tmp_path / "hang"
    os.mkfifo(path)
    return str(path)


def render_children() -> list[psutil.Process]:
    """Without the helper process that Python itself starts for `spawn`."""
    return [
        child
        for child in psutil.Process().children()
        if "spawn_main" in " ".join(child.cmdline())
        and child.status() != psutil.STATUS_ZOMBIE
    ]


def wait_until_dead(child: psutil.Process) -> None:
    while child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
        time.sleep(0.001)


async def test_pool_counts_and_renders(
    tmp_path: Path, make_pool: Callable[..., RenderPool]
) -> None:
    path = write_pdf(tmp_path / "a.pdf", pages=5)
    pool = make_pool(processes=2)
    await pool.warm_up()
    assert len(render_children()) == 2
    assert await pool.count_pages(path) == 5
    pages = await asyncio.gather(
        *(pool.render(path, n, 100) for n in range(1, 6))
    )
    assert all(isinstance(page, RenderedPage) for page in pages)
    assert len({page.jpeg for page in pages}) == 5


async def test_errors_from_the_child(
    tmp_path: Path, make_pool: Callable[..., RenderPool]
) -> None:
    pool = make_pool()
    good = write_pdf(tmp_path / "good.pdf")
    encrypted = write_pdf(tmp_path / "encrypted.pdf", password="secret")
    with pytest.raises(UnreadableFile, match="password"):
        await pool.count_pages(encrypted)
    with pytest.raises(RenderFailed, match="password"):
        await pool.render(encrypted, 1, 100)
    for path, page in ((good, 2), (str(tmp_path / "missing.pdf"), 1)):
        with pytest.raises(RenderFailed) as caught:
            await pool.render(path, page, 100)
        assert str(tmp_path) not in str(caught.value)
    before = render_children()
    assert await pool.count_pages(good) == 1
    assert render_children() == before, (
        "an ordinary error must not cost a process"
    )


async def test_a_hang_costs_one_call(
    tmp_path: Path, hanging_file: str, make_pool: Callable[..., RenderPool]
) -> None:
    good = write_pdf(tmp_path / "a.pdf")
    pool = make_pool(processes=2, timeout_s=1.5)
    await pool.warm_up()
    old = render_children()
    hanging = asyncio.create_task(pool.render(hanging_file, 1, 100))
    await asyncio.sleep(0.1)
    assert await pool.count_pages(good) == 1, "the other process works on"
    assert not hanging.done()
    with pytest.raises(RenderFailed, match="too long"):
        await hanging
    async with asyncio.timeout(10):
        await pool.warm_up()
        assert len(set(old) & set(render_children())) == 1, (
            "only one process was replaced"
        )
        assert (
            await asyncio.gather(*(pool.count_pages(good) for _ in range(4)))
            == [1] * 4
        )


async def test_a_killed_process_costs_one_call(
    tmp_path: Path, hanging_file: str, make_pool: Callable[..., RenderPool]
) -> None:
    good = write_pdf(tmp_path / "a.pdf")
    pool = make_pool()
    await pool.warm_up()
    [child] = render_children()
    call = asyncio.create_task(pool.render(hanging_file, 1, 100))
    waiting = asyncio.create_task(pool.count_pages(good))
    await asyncio.sleep(0.1)
    child.kill()
    with pytest.raises(RenderFailed, match="crashed"):
        await call
    assert await waiting == 1
    assert child not in render_children()


@pytest.mark.parametrize("noticed", [True, False])
async def test_a_process_that_died_while_idle_costs_nothing(
    tmp_path: Path, make_pool: Callable[..., RenderPool], noticed: bool
) -> None:
    good = write_pdf(tmp_path / "a.pdf")
    pool = make_pool()
    await pool.warm_up()
    [child] = render_children()
    child.kill()
    if noticed:
        await asyncio.sleep(0.3)  # the executor knows
    else:
        wait_until_dead(child)
    assert await pool.count_pages(good) == 1
    assert child not in render_children()


async def test_a_cancelled_call_does_not_hand_back_a_busy_process(
    tmp_path: Path, hanging_file: str, make_pool: Callable[..., RenderPool]
) -> None:
    good = write_pdf(tmp_path / "a.pdf")
    pool = make_pool()
    await pool.warm_up()
    call = asyncio.create_task(pool.render(hanging_file, 1, 100))
    await asyncio.sleep(0.1)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    async with asyncio.timeout(10):
        assert await pool.count_pages(good) == 1


async def test_a_caller_cancelled_while_waiting_takes_nothing(
    tmp_path: Path, make_pool: Callable[..., RenderPool]
) -> None:
    good = write_pdf(tmp_path / "a.pdf")
    pool = make_pool()
    calls = [asyncio.create_task(pool.count_pages(good)) for _ in range(5)]
    await asyncio.sleep(0)
    for call in calls[1:4]:
        call.cancel()
    assert await calls[0] == await calls[4] == 1


async def test_close_leaves_no_process_and_no_waiting_caller(
    hanging_file: str, make_pool: Callable[..., RenderPool]
) -> None:
    pool = make_pool(processes=2)
    calls = [
        asyncio.create_task(pool.render(hanging_file, 1, 100)) for _ in range(4)
    ]
    await asyncio.sleep(0.5)
    assert len(render_children()) == 2
    async with asyncio.timeout(5):
        await pool.close()
        results = await asyncio.gather(*calls, return_exceptions=True)
    assert [type(result) for result in results] == [RenderFailed] * 4
    assert render_children() == []


PARENT = """
import asyncio
from ocr_pipeline.config import RenderSettings
from ocr_pipeline.documents.render_pool import RenderPool

async def main():
    pool = RenderPool(RenderSettings(processes=2), 3000)
    await pool.warm_up()
    print("ready", flush=True)
    await asyncio.sleep(60)

if __name__ == "__main__":
    asyncio.run(main())
"""


def test_children_stop_when_the_parent_is_killed(tmp_path: Path) -> None:
    script = tmp_path / "parent.py"
    script.write_text(PARENT)
    with subprocess.Popen(
        [sys.executable, script], stdout=subprocess.PIPE, text=True
    ) as parent:
        assert parent.stdout is not None
        assert parent.stdout.readline() == "ready\n"
        children = psutil.Process(parent.pid).children()
        assert len(children) >= 2
        parent.send_signal(signal.SIGKILL)
    _, alive = psutil.wait_procs(children, timeout=5)
    assert alive == []


def test_children_do_not_load_the_rest_of_the_service() -> None:
    code = (
        "import sys; from ocr_pipeline import child_process;from "
        "ocr_pipeline.documents import render;print([m for m in ('pydantic', "
        "'numpy', 'aiohttp', 'fastapi') if m in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.stdout.strip() == "[]", result.stderr
