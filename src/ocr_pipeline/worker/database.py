"""The worker's view of the database: short retries, then give up loudly."""

import asyncio
import logging
import sqlite3
from collections.abc import Callable
from typing import Concatenate

from ocr_pipeline.store import Database, Store

logger = logging.getLogger(__name__)

RETRY_AFTER_S = (0.1, 0.5, 2.0)


class WorkerDatabase:
    """Repeats a failed call a few times, because losing it can cost a finished
    model call.

    SQLite already waits up to 5 s for a lock. If a call still fails after the
    last try, the `sqlite3.Error` ends the worker (nobody catches it before
    `app.py`) and Docker starts it again.

    Repeating a write is safe: a page or job that has already left its state is
    not changed again.
    """

    def __init__(self, db: Database) -> None:
        self._db = db

    async def run[**P, T](
        self,
        method: Callable[Concatenate[Store, P], T],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        for delay_s in RETRY_AFTER_S:
            try:
                return await self._db.run(method, *args, **kwargs)
            except sqlite3.Error:
                logger.exception(
                    "database call failed", extra={"call": method.__name__}
                )
            await asyncio.sleep(delay_s)
        return await self._db.run(method, *args, **kwargs)
