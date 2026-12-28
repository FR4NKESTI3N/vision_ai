"""One child process per executor, used for rendering and for scoring.

The child loads this file too, so it imports only the standard library.
"""

import contextlib
import multiprocessing
import os
import signal
import threading
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing.connection import wait
from multiprocessing.process import BaseProcess
from pathlib import Path

# --- In the parent ---


def start_executor[*Ts](
    initializer: Callable[[*Ts], object], *args: *Ts
) -> ProcessPoolExecutor:
    """An executor with one process, which starts right away instead of with the
    first call."""
    executor = ProcessPoolExecutor(
        max_workers=1,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initializer,
        initargs=args,
    )
    executor.submit(os.getpid)
    # The child has its own copy of this pipe end now. If ours stays open and
    # the child is killed while it sends a result, the executor's thread waits
    # for the rest forever, and Python waits for that thread at exit. Closing it
    # again later, as the executor does, is harmless.
    with contextlib.suppress(AttributeError):  # private fields, they may change
        executor._result_queue._writer.close()  # type: ignore[attr-defined]
    return executor


def has_died(executor: ProcessPoolExecutor) -> bool:
    """Ask the process itself, because the executor notices a moment later."""
    return bool(
        wait([process.sentinel for process in _processes(executor)], timeout=0)
    )


def kill(executor: ProcessPoolExecutor) -> None:
    for process in _processes(executor):
        process.kill()


def _processes(executor: ProcessPoolExecutor) -> list[BaseProcess]:
    # Python 3.14 adds `kill_workers()`. Until then, the processes are only in a
    # private field, which is None after a shutdown.
    return list((executor._processes or {}).values())


# --- In the child ---


def start_child() -> None:
    """The child stops when its parent wants it to, never outlives it, and is
    first to go when memory runs out."""
    # Ctrl+C reaches the whole process group. The parent decides when its
    # children stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    # If the container runs out of memory, Linux should end a child, which is
    # replaced, and not the service itself. This file does not exist on macOS.
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("1000")
    threading.Thread(target=_exit_with_parent, daemon=True).start()


def _exit_with_parent() -> None:
    """After a SIGKILL of the parent nobody else would stop this process."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(1)
