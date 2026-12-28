"""Circuit breaker for the VLM. Pure state: the VLM stage asks before a call
and reports after it.
"""

import math
import time
from collections import deque
from collections.abc import Callable
from enum import IntEnum

from ocr_pipeline.config import BreakerSettings

# A longer time without a failure ends the outage: nobody was calling, so we
# cannot say the API was down. While pages wait, the next probe starts at most
# one interval after the last failure.
# Three intervals also leave room for a probe that told us nothing, such as a
# render failure.
_MAX_QUIET_INTERVALS = 3


class BreakerState(IntEnum):
    """The values are those of the `ocr_breaker_state` metric."""

    CLOSED = 0  # calls go out normally
    OPEN = 1  # no calls until the next probe
    PROBING = 2  # one call is out to see if the API is back


class CircuitBreaker:
    """`probe` in the reports below is True only for the call that `try_probe`
    allowed.

    Calls that were in flight when the breaker opened still report their
    results. Those only matter for the outage clock. They never change the
    state, because only a probe shows how the API is doing now.
    """

    def __init__(
        self,
        settings: BreakerSettings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._clock = clock
        self._state = BreakerState.CLOSED
        self._failures: deque[bool] = deque(
            maxlen=settings.window
        )  # recent calls, True = failed
        self._next_probe_at = math.inf
        self._outage_started_at: float | None = None
        self._last_failure_at = -math.inf

    @property
    def state(self) -> BreakerState:
        return self._state

    def try_probe(self) -> bool:
        """True if the caller may send one probe now. It must report the
        result or cancel it."""
        now = self._clock()
        if self._state is not BreakerState.OPEN or now < self._next_probe_at:
            return False
        self._state = BreakerState.PROBING
        # Checked at the start of a probe, not at its end, so a long call
        # timeout is not taken for quiet time.
        self._end_outage_if_quiet(now)
        # Counted from the start of a probe, so probes stay one interval
        # apart even if they time out.
        self._next_probe_at = now + self._settings.probe_interval_s
        return True

    def on_success(self, *, probe: bool) -> bool:
        """A call was answered. Returns True if this closed the breaker."""
        self._outage_started_at = None
        if probe and self._state is BreakerState.PROBING:
            self._state = BreakerState.CLOSED
            self._failures.clear()
            return True
        if self._state is BreakerState.CLOSED:
            self._failures.append(False)
        return False

    def on_failure(self, *, probe: bool) -> bool:
        """A call failed. Returns True if this opened a closed breaker, not
        for a failed probe."""
        now = self._clock()
        if not probe:
            self._end_outage_if_quiet(now)
        if self._outage_started_at is None:
            self._outage_started_at = now
        self._last_failure_at = now
        if probe and self._state is BreakerState.PROBING:
            self._state = BreakerState.OPEN
            return False
        if self._state is not BreakerState.CLOSED:
            return False
        self._failures.append(True)
        calls = len(self._failures)
        if calls < self._settings.min_calls:
            return False
        if sum(self._failures) < self._settings.failure_ratio * calls:
            return False
        self._state = BreakerState.OPEN
        self._next_probe_at = now + self._settings.probe_interval_s
        return True

    def cancel_probe(self) -> None:
        """The probe ended without telling us anything (429, render error,
         cancelled).

        Does nothing if the probe already reported its result, so it is safe
        in a `finally`.
        """
        if self._state is BreakerState.PROBING:
            self._state = BreakerState.OPEN

    def outage_exceeded(self) -> bool:
        """True if calls have kept failing for at least the limit, without any
        success.

        Measured from the first failure to the last one, not to the present,
        so time in which
        nobody calls the API never counts by itself.
        """
        if self._outage_started_at is None:
            return False
        return (
            self._last_failure_at - self._outage_started_at
            >= self._settings.outage_limit_s
        )

    def _end_outage_if_quiet(self, now: float) -> None:
        max_quiet_s = _MAX_QUIET_INTERVALS * self._settings.probe_interval_s
        if now - self._last_failure_at > max_quiet_s:
            self._outage_started_at = None
