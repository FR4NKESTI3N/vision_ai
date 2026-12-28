"""What happens to an executor when its process is killed."""

import threading
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import pytest

from ocr_pipeline.child_process import (
    has_died,
    kill,
    start_child,
    start_executor,
)


@pytest.fixture
def executor() -> Iterator[ProcessPoolExecutor]:
    executor = start_executor(start_child)
    writer = executor._result_queue._writer
    yield executor
    # Also without the fix, so that a failing test does not hang at exit.
    writer.close()
    kill(executor)
    executor.shutdown()


def test_a_kill_while_a_large_result_is_sent_does_not_block_forever(
    executor: ProcessPoolExecutor,
) -> None:
    assert executor.submit(abs, -1).result(timeout=20) == 1
    thread = executor._executor_manager_thread
    reader = executor._result_queue._reader
    receive = reader.recv
    sending, killed = threading.Event(), threading.Event()

    def receive_after_the_kill() -> object:
        sending.set()
        killed.wait()
        return receive()

    # The result is larger than the pipe, so the child is stuck in the middle of
    # sending it.
    reader.recv = receive_after_the_kill
    future = executor.submit(bytes, 5_000_000)
    assert sending.wait(20)
    [process] = executor._processes.values()
    kill(executor)
    process.join(5)
    killed.set()

    with pytest.raises(BrokenProcessPool):
        future.result(timeout=5)
    thread.join(5)
    assert not thread.is_alive(), "Python would wait for this thread at exit"


def test_has_died(executor: ProcessPoolExecutor) -> None:
    assert executor.submit(abs, -1).result(timeout=20) == 1
    assert not has_died(executor)
    [process] = executor._processes.values()
    kill(executor)
    process.join(5)
    assert has_died(executor)


def test_closing_twice_is_safe() -> None:
    executor = start_executor(start_child)
    kill(executor)
    executor.shutdown()
    kill(executor)
    executor.shutdown()
    assert not has_died(executor)
