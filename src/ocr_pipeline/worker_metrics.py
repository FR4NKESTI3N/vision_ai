"""Prometheus metrics of the worker."""

from prometheus_client import Counter, Gauge, Histogram

from ocr_pipeline.schemas import Stage

QUEUE_DEPTH = Gauge("ocr_queue_depth", "Pages waiting", ["stage"])
WORKER_LAG = Gauge(
    "ocr_worker_lag_seconds", "Age of the oldest page ready to run", ["stage"]
)
RATE_LIMITED = Counter("ocr_rate_limit_retries", "429s received", ["model"])
RETRIES = Counter(
    "ocr_retries", "Failures that used up an attempt", ["model", "reason"]
)
SEND_RATE = Gauge(
    "ocr_send_rate", "Current send rate, calls per second", ["model"]
)
BREAKER_STATE = Gauge(
    "ocr_breaker_state", "0 closed, 1 open, 2 probing", ["model"]
)
CALLS_IN_FLIGHT = Gauge(
    "ocr_calls_in_flight", "Model calls in flight", ["model"]
)
CALL_SECONDS = Histogram(
    "ocr_call_seconds",
    "Model call time",
    ["model", "outcome"],
    buckets=(
        0.025,
        0.05,
        0.075,
        0.1,
        0.15,
        0.25,
        0.5,
        1,
        1.5,
        2,
        2.5,
        3,
        4.5,
        6,
    ),
)
PAGES = Counter("ocr_pages", "Pages by final state", ["status"])
RENDER_SECONDS = Histogram("ocr_render_seconds", "Page render time", ["stage"])

# Show these two from the start. Otherwise "no 429s so far" looks like a missing
# metric.
for _stage in Stage:
    RATE_LIMITED.labels(_stage.value)
    CALLS_IN_FLIGHT.labels(_stage.value)
