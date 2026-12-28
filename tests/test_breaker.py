import pytest

from ocr_pipeline.breaker import BreakerState, CircuitBreaker
from ocr_pipeline.config import BreakerSettings


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def breaker(clock: Clock) -> CircuitBreaker:
    return CircuitBreaker(BreakerSettings(), clock)


def open_it(breaker: CircuitBreaker) -> None:
    results = [breaker.on_failure(probe=False) for _ in range(10)]
    assert results == [False] * 9 + [True]
    assert breaker.state is BreakerState.OPEN


def start_probe(breaker: CircuitBreaker, clock: Clock) -> None:
    clock.now += 10
    assert breaker.try_probe()


# --- Opening ---


def test_needs_ten_calls_to_open(breaker):
    for _ in range(9):
        assert not breaker.on_failure(probe=False)
    assert breaker.state is BreakerState.CLOSED
    assert breaker.on_failure(probe=False)
    assert breaker.state is BreakerState.OPEN


def test_opens_when_exactly_half_of_the_last_20_failed(breaker):
    for _ in range(100):  # only the last 20 calls count
        breaker.on_success(probe=False)
    results = [breaker.on_failure(probe=False) for _ in range(10)]
    assert results == [False] * 9 + [True]


def test_stays_closed_just_below_half(breaker):
    for _ in range(100):
        breaker.on_success(probe=False)
        breaker.on_success(probe=False)
        assert not breaker.on_failure(probe=False)
    assert breaker.state is BreakerState.CLOSED


# --- Probes ---


def test_no_probe_while_closed(breaker, clock):
    clock.now += 100
    assert not breaker.try_probe()


def test_first_probe_comes_one_interval_after_opening(breaker, clock):
    open_it(breaker)
    assert not breaker.try_probe()
    clock.now += 9.9
    assert not breaker.try_probe()
    clock.now += 0.1
    assert breaker.try_probe()
    assert breaker.state is BreakerState.PROBING


def test_only_one_probe_at_a_time(breaker, clock):
    open_it(breaker)
    start_probe(breaker, clock)
    clock.now += 100
    assert not breaker.try_probe()


def test_failed_probe_opens_again_and_the_next_is_10_s_after_its_start(
    breaker, clock
):
    open_it(breaker)
    start_probe(breaker, clock)
    clock.now += 6  # it timed out
    assert not breaker.on_failure(probe=True)
    assert breaker.state is BreakerState.OPEN
    clock.now += 3.9
    assert not breaker.try_probe()
    clock.now += 0.1
    assert breaker.try_probe()


def test_successful_probe_closes_with_an_empty_window(breaker, clock):
    open_it(breaker)
    start_probe(breaker, clock)
    assert breaker.on_success(probe=True)
    assert breaker.state is BreakerState.CLOSED
    for _ in range(9):  # the old failures are forgotten
        assert not breaker.on_failure(probe=False)
    assert breaker.on_failure(probe=False)


def test_cancelled_probe_opens_again_without_starting_an_outage(breaker, clock):
    open_it(breaker)
    breaker.on_success(probe=False)  # an old call, resets the clock
    start_probe(breaker, clock)
    breaker.cancel_probe()
    assert breaker.state is BreakerState.OPEN
    assert not breaker.try_probe()
    clock.now += 1000
    assert not breaker.outage_exceeded()
    assert breaker.try_probe()


def test_cancel_after_the_result_does_nothing(breaker, clock):
    open_it(breaker)
    start_probe(breaker, clock)
    breaker.on_success(probe=True)
    breaker.cancel_probe()
    assert breaker.state is BreakerState.CLOSED


# --- Calls that were in flight when it opened ---


@pytest.mark.parametrize("probing", [False, True])
def test_old_results_never_change_the_state(breaker, clock, probing):
    open_it(breaker)
    if probing:
        start_probe(breaker, clock)
    state = breaker.state
    for _ in range(30):
        assert not breaker.on_success(probe=False)
        assert not breaker.on_failure(probe=False)
    assert breaker.state is state


# --- The outage clock ---


def test_outage_runs_from_the_first_failure(breaker, clock):
    breaker.on_failure(probe=False)
    clock.now += 5
    for _ in range(9):
        breaker.on_failure(probe=False)
    for _ in range(11):  # the last one fails 115 s after the first failure
        start_probe(breaker, clock)
        breaker.on_failure(probe=True)
    assert not breaker.outage_exceeded()
    start_probe(breaker, clock)
    breaker.on_failure(probe=True)
    assert breaker.outage_exceeded()


def test_failed_probes_do_not_restart_the_outage(breaker, clock):
    open_it(breaker)
    for _ in range(12):
        assert not breaker.outage_exceeded()
        start_probe(breaker, clock)
        breaker.on_failure(probe=True)
    assert breaker.outage_exceeded()  # 12 probes, 120 s


def test_idle_time_is_not_an_outage(breaker, clock):
    breaker.on_success(probe=False)
    clock.now += 3600
    assert not breaker.outage_exceeded()
    breaker.on_failure(probe=False)
    assert not breaker.outage_exceeded()


def test_an_old_success_resets_the_outage_but_keeps_it_open(breaker, clock):
    open_it(breaker)
    clock.now += 5
    breaker.on_success(probe=False)
    assert breaker.state is BreakerState.OPEN
    clock.now += 200
    assert not breaker.outage_exceeded()
    assert breaker.try_probe()
    breaker.on_failure(probe=True)
    assert not breaker.outage_exceeded()  # the clock started with this probe
    for _ in range(12):
        assert not breaker.outage_exceeded()
        start_probe(breaker, clock)
        breaker.on_failure(probe=True)
    assert breaker.outage_exceeded()


def test_queue_empties_during_an_outage(breaker, clock):
    open_it(breaker)
    start_probe(breaker, clock)
    breaker.on_failure(probe=True)
    clock.now += 3600  # no pages, so no probes
    assert not breaker.outage_exceeded()
    assert breaker.try_probe()
    breaker.on_failure(probe=True)
    assert not breaker.outage_exceeded()


def test_last_call_before_a_quiet_hour_failed(breaker, clock):
    breaker.on_failure(probe=False)
    clock.now += 3600
    assert not breaker.outage_exceeded()
    for _ in range(9):
        breaker.on_failure(probe=False)
    start_probe(breaker, clock)
    breaker.on_failure(probe=True)
    assert not breaker.outage_exceeded()  # down for 10 s, not for an hour


def test_an_outage_goes_on_through_a_probe_without_an_answer(breaker, clock):
    open_it(breaker)
    for _ in range(6):
        start_probe(breaker, clock)
        breaker.cancel_probe()
        start_probe(breaker, clock)
        breaker.on_failure(probe=True)
    assert breaker.outage_exceeded()


@pytest.mark.parametrize(
    "call_s", [0, 6, 60], ids=["refused", "timeout", "very long timeout"]
)
def test_an_outage_reaches_the_limit_however_long_calls_take(
    breaker, clock, call_s
):
    open_it(breaker)
    opened_at = clock.now
    while not breaker.outage_exceeded():
        assert clock.now - opened_at < 120 + 10 + call_s
        while not breaker.try_probe():
            clock.now += 1
        clock.now += call_s
        breaker.on_failure(probe=True)
    assert clock.now - opened_at >= 120
