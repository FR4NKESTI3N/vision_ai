"""Token bucket whose rate follows the model API: down on 429s and slow calls,
then slowly up.

There is no background task. Tokens and rate are brought up to date from the
elapsed time whenever they are needed.
"""

import asyncio
import contextlib
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from statistics import fmean

from ocr_pipeline.config import EndpointSettings, ThrottleSettings

logger = logging.getLogger(__name__)

# After waiting exactly long enough, float rounding can leave 0.9999999999 of a
# token. .999... instead of 1 due to inaccurate floating point calc.
_ONE_TOKEN = 1 - 1e-9


class Throttle:
    """Send rate of one model API.

    In any 1-second window at most `burst + rate_per_s` calls get a token,
    because the rate never goes above `rate_per_s` and the bucket never holds
    more than `burst` tokens.
    """

    def __init__(
        self,
        name: str,
        settings: EndpointSettings,
        throttle: ThrottleSettings,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._name = name
        self._top_rate = settings.rate_per_s
        self._burst = settings.burst
        self._latency_alarm_s = settings.latency_alarm_s
        self._settings = throttle
        self._clock = clock

        self._tokens = float(settings.burst)
        self._rate = self._top_rate
        self._updated_at = clock()  # when _tokens and _rate were last brought
        # up to date
        self._resume_at = -math.inf  # end of a Retry-After pause

        self._last_429_cut = -math.inf
        self._last_latency_cut = -math.inf
        self._latencies: deque[float] = deque(maxlen=throttle.latency_window)
        self._latencies_since = -math.inf  # calls sent before this are not in
        # the average

        # asyncio.Lock is first come first served. Its holder is the next caller
        # to get a token.
        self._turn = asyncio.Lock()
        self._rate_raised = asyncio.Event()

    @property
    def rate(self) -> float:
        """Current calls per second. During a pause: the rate at which sending
        will resume."""
        self._update()
        return self._rate

    async def acquire(self) -> None:
        """Wait for a token. Callers are served in the order they arrive.

        Safe to cancel: the token is only taken after the last await, so a
        cancelled caller has
        taken nothing, and leaving the lock lets the next one in.
        """
        async with self._turn:
            # Checked again after every sleep, because a 429 may have cut the
            # rate or started a pause in the meantime.
            while (wait_s := self._seconds_to_next_token()) > 0:
                self._rate_raised.clear()
                with contextlib.suppress(TimeoutError):
                    async with asyncio.timeout(wait_s):
                        await self._rate_raised.wait()
            self._tokens = max(0.0, self._tokens - 1)

    def on_rate_limited(self, retry_after_s: float | None) -> None:
        """The API answered 429: halve the rate, and send nothing until
        `retry_after_s` is over."""
        now = self._update()
        # Calls sent together are rejected together, and that is one signal,
        # not many.
        if now - self._last_429_cut >= self._settings.min_s_between_429_cuts:
            self._last_429_cut = now
            self._cut_rate(now, "429")
        if retry_after_s is not None:
            self._resume_at = max(self._resume_at, now + retry_after_s)

    def on_latency(self, seconds: float) -> None:
        """A call was answered after `seconds`. Halve the rate if the recent
        average is too high.

        Only calls sent after the last rate cut count. Calls sent before it,
        finished or still in flight, show how the API coped with the old rate.
        Without this rule one short spike would cut the rate twice: up to 30
        slow VLM calls are in flight at the first cut, and they would fill the
        20-call average again by the time the next cut is allowed.
        """
        now = self._update()
        if now - seconds < self._latencies_since:
            return
        self._latencies.append(seconds)
        if (
            len(self._latencies) == self._latencies.maxlen
            and fmean(self._latencies) > self._latency_alarm_s
            and now - self._last_latency_cut
            >= self._settings.min_s_between_latency_cuts
        ):
            self._last_latency_cut = now
            self._cut_rate(now, "latency")

    def restart_at_half_rate(self) -> None:
        """The API is back after an outage: start at half the top rate, whatever
        it was before."""
        now = self._update()
        self._set_rate(self._top_rate * self._settings.slowdown_factor, now)
        # The only sudden change that can shorten a wait, so the next caller
        #   must look again.
        self._rate_raised.set()

    def _cut_rate(self, now: float, reason: str) -> None:
        floor = self._top_rate * self._settings.floor
        self._set_rate(
            max(floor, self._rate * self._settings.slowdown_factor), now
        )
        logger.warning(
            "send rate cut",
            extra={
                "model": self._name,
                "reason": reason,
                "rate_per_s": round(self._rate, 3),
            },
        )

    def _set_rate(self, rate: float, now: float) -> None:
        self._rate = rate
        self._latencies.clear()
        self._latencies_since = now

    def _update(self) -> float:
        """Add the tokens and the rate recovery earned since the last update.
        Returns the time.

        Nothing is earned during a pause. Otherwise a long Retry-After would
        end at full speed, without any sign that the API can take it.
        """
        now = self._clock()
        elapsed = now - max(self._updated_at, self._resume_at)
        if elapsed > 0:
            old_rate = self._rate
            recovered = self._top_rate * self._settings.recovery_per_s * elapsed
            self._rate = min(self._top_rate, old_rate + recovered)
            # The rate rises in a straight line, so its average is the middle
            # of both ends. If it reached the top on the way this is slightly
            # too low, which is the safe side.
            earned = (old_rate + self._rate) / 2 * elapsed
            self._tokens = min(self._burst, self._tokens + earned)
            self._updated_at = now
        return now

    def _seconds_to_next_token(self) -> float:
        now = self._update()
        pause = max(0.0, self._resume_at - now)
        if self._tokens >= _ONE_TOKEN:
            return pause
        # At the current rate. It may recover a little meanwhile, so this is
        #   never too short.
        return pause + (1 - self._tokens) / self._rate
