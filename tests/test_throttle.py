"""The throttle, mostly in simulated time: waits are exact and take no real
time."""

import asyncio
import random
import time
from collections.abc import Awaitable, Callable, Coroutine
from itertools import pairwise

import pytest

from ocr_pipeline.config import (
    EndpointSettings,
    LayoutSettings,
    ThrottleSettings,
    VlmSettings,
)
from ocr_pipeline.throttle import Throttle


class SimulatedTimeLoop(asyncio.SelectorEventLoop):
    """An event loop whose clock jumps to the next timer as soon as nothing else
    can run."""

    now = 1000.0

    def time(self) -> float:
        return self.now

    def _run_once(self) -> None:
        if not self._ready and self._scheduled:
            self.now = max(self.now, self._scheduled[0]._when)
        super()._run_once()


def simulate[T](test: Callable[[], Coroutine[None, None, T]]) -> T:
    with asyncio.Runner(loop_factory=SimulatedTimeLoop) as runner:
        return runner.run(test())


def now() -> float:
    return asyncio.get_running_loop().time()


def make(settings: EndpointSettings | None = None) -> Throttle:
    clock = asyncio.get_running_loop().time
    return Throttle(
        "test", settings or VlmSettings(), ThrottleSettings(), clock
    )


async def seconds(awaitable: Awaitable[object]) -> float:
    start = now()
    await awaitable
    return now() - start


def most_in_one_second(times: list[float]) -> int:
    """Most sends in any window of exactly 1 second, both ends included."""
    most = start = 0
    for end, at in enumerate(times):
        while at - times[start] > 1.0:
            start += 1
        most = max(most, end - start + 1)
    return most


# --- Token bucket ---


@pytest.mark.parametrize(
    ("settings", "limit"), [(VlmSettings(), 10), (LayoutSettings(), 100)]
)
def test_steady_load_uses_the_rate_and_stays_under_the_server_limit(
    settings, limit
):
    async def run() -> list[float]:
        throttle = make(settings)
        times = []
        while now() < 1020:
            await throttle.acquire()
            times.append(now())
        return times

    times = simulate(run)
    assert most_in_one_second(times) == limit
    assert len(times) == pytest.approx(
        20 * settings.rate_per_s, abs=settings.burst + 1
    )


@pytest.mark.parametrize(
    ("settings", "limit"), [(VlmSettings(), 10), (LayoutSettings(), 100)]
)
@pytest.mark.parametrize("seed", range(20))
def test_limit_holds_with_random_gaps_cuts_pauses_and_restarts(
    settings, limit, seed
):
    rng = random.Random(seed)

    async def run() -> list[float]:
        throttle = make(settings)
        times = []

        async def send() -> None:
            await throttle.acquire()
            times.append(now())

        async with asyncio.TaskGroup() as tasks:
            for _ in range(300):
                waiting = [
                    tasks.create_task(send()) for _ in range(rng.randint(0, 8))
                ]
                await asyncio.sleep(rng.choice([0, 0.01, 0.1, 0.5]))
                match rng.randint(0, 30):
                    case 0:
                        throttle.on_rate_limited(rng.choice([None, 0.3, 2.0]))
                    case 1:
                        throttle.restart_at_half_rate()
                    case 2 if waiting:
                        rng.choice(waiting).cancel()
        return times

    times = simulate(run)
    assert len(times) > 500
    assert most_in_one_second(times) <= limit


async def test_limit_holds_in_real_time():
    throttle = Throttle("test", VlmSettings(), ThrottleSettings())
    times = []
    for _ in range(12):
        await throttle.acquire()
        times.append(time.monotonic())
    assert most_in_one_second(times) <= 10
    assert times[-1] - times[0] < 1.5  # 11 gaps of 0.105 s


def test_idle_time_saves_up_no_more_than_the_burst():
    async def run() -> list[float]:
        throttle = make(LayoutSettings())
        await asyncio.sleep(3600)
        return [await seconds(throttle.acquire()) for _ in range(6)]

    waits = simulate(run)
    assert waits[:5] == [0] * 5
    assert waits[5] == pytest.approx(1 / 95)


# --- Waiting callers ---


def test_first_come_first_served():
    async def run() -> list[int]:
        throttle = make()
        order = []

        async def caller(number: int) -> None:
            await throttle.acquire()
            order.append(number)

        async with asyncio.TaskGroup() as tasks:
            for number in range(20):
                tasks.create_task(caller(number))
                # New callers arrive while others wait.
                await asyncio.sleep(0.03)
        return order

    assert simulate(run) == list(range(20))


@pytest.mark.parametrize(
    "cancelled", [0, 2, 4], ids=["next in line", "middle", "last"]
)
def test_a_cancelled_caller_costs_no_token_and_blocks_nobody(cancelled):
    async def run() -> list[float]:
        throttle = make()
        await throttle.acquire()
        start = now()
        times = []

        async def caller() -> None:
            await throttle.acquire()
            times.append(now() - start)

        tasks = [asyncio.create_task(caller()) for _ in range(5)]
        await asyncio.sleep(0.05)
        tasks[cancelled].cancel()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        assert [i for i, r in enumerate(results) if r is not None] == [
            cancelled
        ]
        return times

    # The other four get the first four tokens, on time.
    assert simulate(run) == pytest.approx([n / 9.5 for n in range(1, 5)])


def test_cancelled_at_the_moment_the_token_is_ready():
    async def run() -> float:
        throttle = make()
        await throttle.acquire()
        task = asyncio.create_task(throttle.acquire())
        # Same wake-up time as the caller, and this timer was set first.
        asyncio.get_running_loop().call_later(1 / 9.5, task.cancel)
        with pytest.raises(asyncio.CancelledError):
            await task
        return await seconds(throttle.acquire())

    assert simulate(run) == pytest.approx(0, abs=1e-6)


def test_a_pause_holds_back_callers_that_are_already_waiting():
    async def run() -> list[float]:
        throttle = make()
        await throttle.acquire()
        start = now()
        waiting = [
            asyncio.create_task(seconds(throttle.acquire())) for _ in range(2)
        ]
        await asyncio.sleep(0.05)
        throttle.on_rate_limited(3.0)
        waits = await asyncio.gather(*waiting)
        assert now() - start == pytest.approx(waits[1])
        return waits

    first, second = simulate(run)
    # 0.05 s at 9.5/s earned 0.475 of a token. The rest is earned at half rate
    # after the pause.
    # The rate recovers a little meanwhile, so waiting may end slightly later
    # than needed.
    assert first == pytest.approx(3.05 + 0.525 / 4.75, abs=0.005)
    assert second - first == pytest.approx(1 / 4.75, abs=0.01)


def test_a_cut_slows_callers_that_are_already_waiting():
    async def run() -> float:
        throttle = make()
        await throttle.acquire()
        waiting = asyncio.create_task(seconds(throttle.acquire()))
        await asyncio.sleep(0)
        throttle.on_rate_limited(None)
        return await waiting

    assert simulate(run) == pytest.approx(1 / 4.75, abs=0.01)


def test_a_restart_wakes_a_caller_waiting_at_a_very_low_rate():
    async def run() -> float:
        throttle = make()
        for _ in range(6):
            await asyncio.sleep(1)
            throttle.on_rate_limited(None)
        await throttle.acquire()
        waiting = asyncio.create_task(seconds(throttle.acquire()))
        await asyncio.sleep(0)
        assert throttle.rate < 1
        throttle.restart_at_half_rate()
        return await waiting

    assert simulate(run) == pytest.approx(1 / 4.75, abs=0.01)


# --- 429s ---


def test_429s_halve_the_rate_at_most_once_per_second():
    async def run() -> None:
        throttle = make()
        for _ in range(5):
            throttle.on_rate_limited(None)
        assert throttle.rate == pytest.approx(4.75)
        await asyncio.sleep(0.99)
        throttle.on_rate_limited(None)
        assert throttle.rate == pytest.approx(4.75 + 0.99 * 0.475)
        await asyncio.sleep(0.01)
        throttle.on_rate_limited(None)
        assert throttle.rate == pytest.approx((4.75 + 0.475) / 2)

    simulate(run)


def test_rate_has_a_floor():
    async def run() -> None:
        throttle = make()
        for _ in range(50):
            throttle.on_rate_limited(None)
            assert throttle.rate >= 0.475
            await asyncio.sleep(1)
        throttle.on_rate_limited(None)
        assert throttle.rate == pytest.approx(0.475)

    simulate(run)


def test_rate_recovers_in_a_straight_line_up_to_the_top():
    async def run() -> None:
        throttle = make()
        throttle.on_rate_limited(None)
        await asyncio.sleep(4)
        assert throttle.rate == pytest.approx(9.5 * 0.7)
        await asyncio.sleep(5.9)
        assert throttle.rate < 9.5
        await asyncio.sleep(0.2)
        assert throttle.rate == 9.5

    simulate(run)


def test_tokens_earned_do_not_depend_on_how_often_the_rate_is_read():
    async def run(reads: int) -> float:
        throttle = make(LayoutSettings(burst=1000))
        for _ in range(1000):
            await throttle.acquire()
        throttle.on_rate_limited(None)
        for _ in range(reads):
            await asyncio.sleep(4 / reads)
            assert throttle.rate > 0
        sent = 0
        while await seconds(throttle.acquire()) == 0:
            sent += 1
        return sent

    # The rate goes from 47.5 to 66.5 in 4 s.
    assert (
        simulate(lambda: run(1))
        == simulate(lambda: run(400))
        == 4 * (47.5 + 66.5) / 2
    )


def test_nothing_is_sent_or_recovered_during_a_pause():
    async def run() -> None:
        throttle = make(LayoutSettings())
        throttle.on_rate_limited(30.0)
        waits = [await seconds(throttle.acquire()) for _ in range(6)]
        # Then at most one burst, at half rate.
        assert waits[:5] == pytest.approx([30, 0, 0, 0, 0])
        assert waits[5] == pytest.approx(1 / 47.5, rel=0.01)
        assert throttle.rate == pytest.approx(47.5, rel=0.01)

    simulate(run)


def test_a_shorter_retry_after_does_not_end_a_longer_pause():
    async def run() -> float:
        throttle = make()
        throttle.on_rate_limited(5.0)
        await asyncio.sleep(1)
        throttle.on_rate_limited(0.5)
        return await seconds(throttle.acquire())

    assert simulate(run) == pytest.approx(4)


def test_a_later_retry_after_extends_the_pause_even_without_a_cut():
    async def run() -> float:
        throttle = make()
        throttle.on_rate_limited(1.0)
        await asyncio.sleep(0.5)
        throttle.on_rate_limited(2.0)
        assert throttle.rate == pytest.approx(4.75)
        return await seconds(throttle.acquire())

    assert simulate(run) == pytest.approx(2)


# --- Slow calls ---


def test_latency_alarm_needs_a_full_window_above_the_limit():
    async def run() -> None:
        throttle = make()
        for _ in range(19):
            throttle.on_latency(5.0)
        assert throttle.rate == 9.5
        throttle.on_latency(5.0)
        assert throttle.rate == pytest.approx(4.75)

    simulate(run)


def test_normal_latency_never_cuts():
    async def run() -> None:
        throttle = make()
        for _ in range(100):
            throttle.on_latency(3.0)
        assert throttle.rate == 9.5

    simulate(run)


def test_calls_sent_before_a_cut_cannot_cause_a_second_one():
    async def run() -> None:
        throttle = make()
        for _ in range(20):
            throttle.on_latency(6.0)
        assert throttle.rate == pytest.approx(4.75)
        # A second cut is allowed after 5 s, but these calls left before the
        # first one.
        await asyncio.sleep(5.5)
        for _ in range(30):
            throttle.on_latency(6.0)
        assert throttle.rate == pytest.approx(9.5 * (0.5 + 5.5 * 0.05))
        # These were sent after it, and are still slow.
        await asyncio.sleep(1)
        for _ in range(19):
            throttle.on_latency(6.0)
        assert throttle.rate == pytest.approx(9.5 * (0.5 + 6.5 * 0.05))
        throttle.on_latency(6.0)
        assert throttle.rate == pytest.approx(9.5 * (0.5 + 6.5 * 0.05) / 2)

    simulate(run)


def test_latency_cuts_are_at_least_five_seconds_apart():
    async def run() -> list[float]:
        throttle = make(LayoutSettings())
        cuts = []
        rate = throttle.rate
        while now() < 1016:
            await asyncio.sleep(0.01)
            throttle.on_latency(0.3)
            if throttle.rate < rate:
                cuts.append(now())
            rate = throttle.rate
        return cuts

    cuts = simulate(run)
    assert len(cuts) == 4
    assert min(b - a for a, b in pairwise(cuts)) >= 5


def test_restart_sets_half_the_top_rate_from_above_and_below():
    async def run() -> None:
        throttle = make()
        throttle.restart_at_half_rate()
        assert throttle.rate == pytest.approx(4.75)
        for _ in range(4):
            throttle.on_rate_limited(None)
            await asyncio.sleep(1)
        assert throttle.rate < 2
        throttle.restart_at_half_rate()
        assert throttle.rate == pytest.approx(4.75)

    simulate(run)
