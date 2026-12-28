"""Decides who gets the next free render process."""

import asyncio
import heapq
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import IntEnum
from itertools import count

from ocr_pipeline.documents.render_pool import RenderPool


class Priority(IntEnum):
    """Lower goes first."""

    COUNT_PAGES = 0
    RENDER_PAGE = 1


class RenderTurns:
    """A semaphore with priorities in front of the render pool, one turn per
    process.

    The first stream event waits for the page count (target: 200 ms). Counting
    takes a few milliseconds, but up to 50 page renders of both stages can be
    waiting, so counting goes first.

    Page renders are first come, first served. Each stage can have at most
    `max_in_flight` of them waiting, so neither stage can shut out the other.
    """

    def __init__(self, pool: RenderPool, processes: int) -> None:
        self._pool = pool
        self._free = processes
        # A heap.
        self._waiting: list[tuple[Priority, int, asyncio.Future[None]]] = []
        self._arrivals = count()  # keeps the order of arrival within a priority

    @asynccontextmanager
    async def turn(self, priority: Priority) -> AsyncIterator[RenderPool]:
        """While this is held, a render process is free for the caller."""
        await self._acquire(priority)
        try:
            yield self._pool
        finally:
            self._release()

    async def _acquire(self, priority: Priority) -> None:
        if self._free > 0:  # then nobody is waiting
            self._free -= 1
            return
        turn = asyncio.get_running_loop().create_future()
        heapq.heappush(self._waiting, (priority, next(self._arrivals), turn))
        try:
            await turn
        except asyncio.CancelledError:
            # We got the turn and were cancelled right after.
            if not turn.cancelled():
                self._release()
            raise

    def _release(self) -> None:
        """Hand the turn to the next in line. Has no `await`, so it cannot be
        interrupted."""
        while self._waiting:
            _, _, turn = heapq.heappop(self._waiting)
            # Done here means that the waiting task was cancelled.
            if not turn.done():
                turn.set_result(None)
                return
        self._free += 1
