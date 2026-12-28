"""Run the mock models: `python -m ocr_pipeline.mock_models`."""

import uvicorn

from ocr_pipeline.config import Settings
from ocr_pipeline.mock_models.app import create_app
from ocr_pipeline.telemetry import configure_logging


def main() -> None:
    settings = Settings()
    configure_logging("mock-models", settings.log_level)
    uvicorn.run(
        create_app(),
        host=settings.host,
        port=settings.mock_port,
        log_config=None,
        access_log=False,
        # Longer than any client keeps an idle connection. Otherwise a call
        # could be sent just as we close it, and look like a model failure.
        timeout_keep_alive=75,
        # Calls that never answer would otherwise hold up the shutdown.
        timeout_graceful_shutdown=2,
    )


if __name__ == "__main__":
    main()
