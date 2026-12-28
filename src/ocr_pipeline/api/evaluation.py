"""Runs the scoring for POST /evaluate in one separate process.

That process loads this module too, so it does not import FastAPI. The other way
round, the api does not import the scoring code, which would load NumPy a second
time.
"""

import asyncio
import logging
import os
import resource
import sys
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

from ocr_pipeline.child_process import kill, start_child, start_executor
from ocr_pipeline.telemetry import configure_logging

logger = logging.getLogger(__name__)

_EMPTY_REQUEST = b'{"output": {"pages": []}, "ground_truth": {"pages": []}}'
# What one request may use on top of the idle process. The api container has 200
# MB for this process, the api itself and up to three copies of a 10 MB body on
# their way here.
_MEMORY_PER_REQUEST = 60 * 1024 * 1024


class InvalidEvaluation(ValueError):
    """The request cannot be scored. The message is safe to show the client."""


class EvaluationCrashed(Exception):
    """The metrics process died while it worked on this request."""


class EvaluationProcess:
    """One process, replaced when it dies. The caller makes sure to send one
    request at a time."""

    def __init__(
        self, max_tree_nodes: int, max_items: int, log_level: str
    ) -> None:
        self._limits = (max_tree_nodes, max_items)
        self._log_level = log_level
        self._executor = self._start()

    async def score(self, body: bytes) -> bytes:
        """Raises InvalidEvaluation or EvaluationCrashed."""
        try:
            future = self._executor.submit(_score, body, *self._limits)
        except BrokenProcessPool:
            # It died during an earlier request or while idle.
            logger.warning("the metrics process died, starting a new one")
            self._executor.shutdown(wait=False)
            self._executor = self._start()
            future = self._executor.submit(_score, body, *self._limits)
        try:
            return await asyncio.wrap_future(future)
        except BrokenProcessPool as error:
            raise EvaluationCrashed from error
        finally:
            # The future holds the exception, whose traceback holds this frame
            # with the future and the body. Without this, each failed request
            # would keep its body in memory.
            del future

    async def close(self) -> None:
        kill(self._executor)
        await asyncio.to_thread(self._executor.shutdown)

    def _start(self) -> ProcessPoolExecutor:
        return start_executor(_start_child, self._log_level)


# --- In the metrics process ---


def _start_child(log_level: str) -> None:
    configure_logging("api", log_level)
    start_child()
    # NumPy would start a thread per CPU for matrix work that we do not do.
    # Their reserved memory counts as used, so `_limit_memory` would allow too
    # much.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    # This loads the scoring code, so that the first request does not have to
    # wait for it.
    _score(_EMPTY_REQUEST, max_tree_nodes=10, max_items=10)
    _limit_memory()


def _limit_memory() -> None:
    """Without this, Linux would pick a process to kill, and that could be the
    api.

    Python raises a MemoryError at the limit. The JSON parser is not Python and
    ends the process, which is then replaced.
    """
    if sys.platform != "linux":
        return  # macOS has no such limit
    status = Path("/proc/self/status").read_text()
    [idle_kb] = [
        line.split()[1]
        for line in status.splitlines()
        if line.startswith("VmData:")
    ]
    limit = int(idle_kb) * 1024 + _MEMORY_PER_REQUEST
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


def _score(body: bytes, max_tree_nodes: int, max_items: int) -> bytes:
    from ocr_pipeline.evaluation.evaluate import InvalidInput, evaluate_json

    try:
        return evaluate_json(body, max_tree_nodes, max_items)
    except InvalidInput as error:
        # The api would have to import the scoring code to receive the original
        # exception.
        raise InvalidEvaluation(str(error)) from None
    except MemoryError:
        raise InvalidEvaluation(
            "Comparing these documents needs too much memory."
        ) from None
