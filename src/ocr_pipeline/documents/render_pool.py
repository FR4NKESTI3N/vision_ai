"""Runs `render.py` in separate processes, so a crash or a hang there costs one
page at most."""

import asyncio
import logging
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

from ocr_pipeline.child_process import (
    has_died,
    kill,
    start_child,
    start_executor,
)
from ocr_pipeline.config import RenderSettings
from ocr_pipeline.documents import render
from ocr_pipeline.documents.render import RenderedPage, UnreadableFile

logger = logging.getLogger(__name__)


class RenderFailed(Exception):
    """A crash, a timeout or a bad page. The message is safe to show to the
    client."""


class RenderPool:
    """N executors with one process each. An executor does one call at a time.

    One executor with N processes would be simpler, but when one of its
    processes dies, all calls in progress fail, and a single process that hangs
    cannot be stopped.
    """

    def __init__(self, settings: RenderSettings, max_side_px: int) -> None:
        self._settings = settings
        self._max_side_px = max_side_px
        self._closed = False
        self._executors: set[ProcessPoolExecutor] = set()
        self._idle: asyncio.Queue[ProcessPoolExecutor] = asyncio.Queue()
        for _ in range(settings.processes):
            self._idle.put_nowait(self._start())

    async def warm_up(self) -> None:
        """Wait until every process has started and loaded its libraries."""
        started = [executor.submit(render.load) for executor in self._executors]
        await asyncio.gather(
            *(asyncio.wrap_future(future) for future in started)
        )

    async def count_pages(self, path: str) -> int:
        """Raises UnreadableFile if the file is the problem, otherwise
        RenderFailed."""
        return await self._call(
            self._settings.count_timeout_s, render.count_pages, path
        )

    async def render(self, path: str, file_page: int, dpi: int) -> RenderedPage:
        """Raises RenderFailed."""
        try:
            return await self._call(
                self._settings.page_timeout_s,
                render.render_page,
                path,
                file_page,
                dpi,
                self._max_side_px,
                self._settings.jpeg_quality,
            )
        except UnreadableFile as error:
            raise RenderFailed(str(error)) from error

    async def close(self) -> None:
        """Stop all processes. Calls in progress or waiting raise
        RenderFailed."""
        self._closed = True
        executors = list(self._executors)
        self._executors.clear()
        for executor in executors:
            kill(executor)
        await asyncio.gather(
            *(asyncio.to_thread(executor.shutdown) for executor in executors)
        )

    async def _call[*Ts, T](
        self, timeout_s: float, function: Callable[[*Ts], T], *args: *Ts
    ) -> T:
        executor = await self._idle.get()
        if has_died(executor) and not self._closed:
            # It died while idle, for example because memory ran out. This file
            # is not the cause.
            executor = self._replace(executor)
        future: Future[T] | None = None
        broken = False
        try:
            future = executor.submit(function, *args)
            async with asyncio.timeout(timeout_s):
                return await asyncio.wrap_future(future)
        except UnreadableFile:
            raise
        except TimeoutError as error:
            raise RenderFailed("Reading the file took too long.") from error
        except BrokenProcessPool as error:
            broken = True
            raise RenderFailed("Reading the file crashed.") from error
        except Exception as error:
            raise RenderFailed("The file could not be read.") from error
        finally:
            # After a timeout or a cancelled call the process is still busy with
            # the old work.
            busy = future is None or not future.done()
            if (broken or busy) and not self._closed:
                executor = self._replace(executor)
            self._idle.put_nowait(executor)

    def _start(self) -> ProcessPoolExecutor:
        executor = start_executor(start_child)
        # So that no page has to wait for the libraries.
        executor.submit(render.load)
        self._executors.add(executor)
        return executor

    def _replace(self, executor: ProcessPoolExecutor) -> ProcessPoolExecutor:
        logger.warning(
            "Replacing a render process that crashed or did not finish"
        )
        kill(executor)
        executor.shutdown(wait=False)
        self._executors.discard(executor)
        return self._start()
