"""Prometheus metrics of the api."""

from prometheus_client import Counter, Gauge, Histogram

UPLOADS = Counter("ocr_uploads", "Uploads by outcome", ["outcome"])
OPEN_STREAMS = Gauge("ocr_open_streams", "Clients connected to an event stream")
EVENTS_SENT = Counter("ocr_events_sent", "Stream events sent", ["type"])
EVALUATE_SECONDS = Histogram(
    "ocr_evaluate_seconds",
    "Time to score one /evaluate request, without waiting and reading the body",
    ["outcome"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30),
)
