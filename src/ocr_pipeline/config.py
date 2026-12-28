"""All settings, with their default values.

Every value can be changed with an environment variable: prefix `OCR_`, and
`__` between a group and its field, for example `OCR_VLM__RATE_PER_S=4`.
"""

from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EndpointSettings(BaseModel):
    """How we call one model API."""

    url: str
    rate_per_s: float = Field(gt=0)
    burst: int = Field(ge=1)  # Max available tokens in the bucket.
    max_in_flight: int = Field(ge=1)  # Max pages being worked on at once.
    timeout_s: float = Field(gt=0)
    latency_alarm_s: float = Field(gt=0)
    max_attempts: int = Field(ge=1)
    retry_base_s: float = Field(ge=0)
    dpi: int = Field(gt=0)


class LayoutSettings(EndpointSettings):
    url: str = "http://localhost:9000/v1/predict/layout"
    rate_per_s: float = 95.0
    burst: int = 5
    max_in_flight: int = 20
    timeout_s: float = 1.0
    latency_alarm_s: float = 0.150
    # There is no fallback, so the retries must outlast a short outage.
    # The random waits between them add up to 11 s on average and 23 s at most.
    max_attempts: int = 8
    retry_base_s: float = 0.2
    dpi: int = 100


class VlmSettings(EndpointSettings):
    url: str = "http://localhost:9000/v1/predict/vlm"
    rate_per_s: float = 9.5
    burst: int = 1
    max_in_flight: int = 30
    timeout_s: float = 6.0
    latency_alarm_s: float = 4.5
    max_attempts: int = 3
    retry_base_s: float = 1.0
    dpi: int = 200


class ThrottleSettings(BaseModel):
    """How the send rate reacts to 429s and slow calls. Same rules for both
    models."""

    slowdown_factor: float = 0.5
    min_s_between_429_cuts: float = 1.0
    min_s_between_latency_cuts: float = 5.0
    recovery_per_s: float = 0.05  # share of the top rate
    floor: float = 0.05  # share of the top rate
    latency_window: int = 20  # no of calls to sample for latency.
    retry_delay_cap_s: float = 10.0


class BreakerSettings(BaseModel):
    """Circuit breaker for the VLM only."""

    window: int = 20  # calls
    min_calls: int = 10
    failure_ratio: float = 0.5
    probe_interval_s: float = 10.0
    outage_limit_s: float = 120.0


class LimitSettings(BaseModel):
    max_upload_bytes: int = 200 * 1024 * 1024
    max_pages_per_job: int = 100
    max_image_side_px: int = 3000
    max_unfinished_jobs: int = 200
    retry_after_s: int = 30  # sent with the 429 for a full queue
    max_evaluate_bytes: int = 10 * 1024 * 1024
    # Pages, blocks and key-value pairs of both documents. As many as fit in the
    # memory of the scoring process: about 120 blocks per page for two
    # documents of 100 pages.
    max_evaluate_items: int = 25_000
    evaluate_body_timeout_s: float = 30.0
    max_tree_nodes: int = 500


class RenderSettings(BaseModel):
    processes: int = 2
    count_timeout_s: float = 30.0
    page_timeout_s: float = 30.0
    jpeg_quality: int = 85


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="OCR_", env_nested_delimiter="__"
    )

    data_dir: Path = Path("data")
    host: str = "127.0.0.1"
    api_port: int = 8000
    worker_port: int = 8001
    mock_port: int = 9000
    log_level: str = "INFO"
    poll_interval_s: float = 0.020
    keepalive_s: float = 15.0

    layout: LayoutSettings = LayoutSettings()
    vlm: VlmSettings = VlmSettings()
    throttle: ThrottleSettings = ThrottleSettings()
    breaker: BreakerSettings = BreakerSettings()
    limits: LimitSettings = LimitSettings()
    render: RenderSettings = RenderSettings()

    @property
    def db_path(self) -> Path:
        return self.data_dir / "pipeline.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def worker_lock_path(self) -> Path:
        return self.data_dir / "worker.lock"
