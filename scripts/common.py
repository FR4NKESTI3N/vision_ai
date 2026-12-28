"""What the benchmark, the crash test and the memory test share."""

import argparse
import asyncio
import contextlib
import math
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import AsyncIterator, Coroutine, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import aiohttp

from ocr_pipeline.testdocs.draw import write_pdf
from ocr_pipeline.testdocs.truth import DocSpec

PROJECT = Path(__file__).resolve().parent.parent
MB = 1024 * 1024


def argument_parser(description: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    for name, port in (("api", 8000), ("worker", 8001), ("mock", 9000)):
        parser.add_argument(
            f"--{name}",
            default=f"http://127.0.0.1:{port}",
            help="its address (%(default)s)",
        )
    parser.add_argument(
        "--docs",
        type=Path,
        default=Path(tempfile.gettempdir()) / "ocr-pipeline-testdocs",
        help="folder for the generated PDFs, which are used again next time "
        "(%(default)s)",
    )
    return parser


def run(main: Coroutine[Any, Any, bool]) -> None:
    """Exit code 0 if `main` returns True, otherwise 1.

    Ctrl+C and SIGTERM both cancel it, so that it can put the mock's settings
    back.
    """

    async def with_sigterm() -> bool:
        task = asyncio.current_task()
        assert task
        asyncio.get_running_loop().add_signal_handler(
            signal.SIGTERM, task.cancel
        )
        return await main

    try:
        sys.exit(0 if asyncio.run(with_sigterm()) else 1)
    except (KeyboardInterrupt, asyncio.CancelledError):
        sys.exit("Stopped.")
    except aiohttp.ClientConnectorError as error:
        sys.exit(
            f"{error}\nIs the stack running? Start it with: docker compose up "
            "--build -d --wait"
        )


# --- Test documents ---


def make_pdfs(specs: Sequence[DocSpec], folder: Path) -> list[Path]:
    """Write the PDFs that are not there yet."""
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / spec.file_name for spec in specs]
    missing = [
        (spec, path)
        for spec, path in zip(specs, paths, strict=True)
        if not path.exists()
    ]
    if missing:
        print(
            f"Writing {len(missing)} test documents to {folder} ...", flush=True
        )
        with ProcessPoolExecutor() as pool:
            list(pool.map(_make_pdf, *zip(*missing, strict=True)))
    return paths


def _make_pdf(spec: DocSpec, path: Path) -> None:
    partial = path.with_suffix(".part")
    write_pdf(spec, partial)
    partial.rename(path)  # an interrupted run leaves no broken PDF


# --- The services ---


class Mock:
    """The control and stats endpoints of the mock models."""

    def __init__(self, http: aiohttp.ClientSession, url: str) -> None:
        self._http = http
        self._url = url

    async def control(
        self, changes: dict[str, dict[str, float]]
    ) -> dict[str, dict[str, float]]:
        """Returns all settings after the change."""
        async with self._http.post(
            f"{self._url}/control", json=changes
        ) as response:
            response.raise_for_status()
            settings: dict[str, dict[str, float]] = await response.json()
            return settings

    @contextlib.asynccontextmanager
    async def changed(
        self, changes: dict[str, dict[str, float]]
    ) -> AsyncIterator[None]:
        """Other settings inside the block. Afterwards the old ones, whatever
        happened."""
        before = await self.control({})
        try:
            await self.control(changes)
            yield
        finally:
            await self.control(before)

    async def stats(self, job_id: str = "") -> dict[str, Any]:
        async with self._http.get(
            f"{self._url}/stats", params={"job_id": job_id}
        ) as response:
            response.raise_for_status()
            stats: dict[str, Any] = await response.json()
            return stats


async def read_metrics(
    http: aiohttp.ClientSession, url: str
) -> dict[str, float]:
    """Prometheus metrics by name. Labels are dropped, so use it only for those
    with one value."""
    async with http.get(f"{url}/metrics") as response:
        response.raise_for_status()
        text = await response.text()
    return {
        name: float(value)
        for name, value in re.findall(r"^(\w+)(?:\{.*\})? (\S+)$", text, re.M)
    }


def compose(*arguments: str) -> str:
    """Run `docker compose` for this project and return its output."""
    done = subprocess.run(
        ["docker", "compose", *arguments],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        sys.exit(f"docker compose {' '.join(arguments)} failed:\n{done.stderr}")
    return done.stdout.strip()


# --- Output ---


def percentile(values: Sequence[float], percent: float) -> float:
    """Nearest rank: always one of the measured values. NaN if there are
    none."""
    if not values:
        return math.nan
    return sorted(values)[max(0, math.ceil(len(values) * percent / 100) - 1)]


def print_check(ok: bool, text: str) -> bool:
    print(f"  {'PASS' if ok else 'FAIL'}  {text}")
    return ok
