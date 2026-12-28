"""The HTTP endpoints. Everything that could block runs in a thread or in
another process."""

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from starlette.requests import ClientDisconnect

from ocr_pipeline.api.evaluation import (
    EvaluationCrashed,
    EvaluationProcess,
    InvalidEvaluation,
)
from ocr_pipeline.api.metrics import EVALUATE_SECONDS
from ocr_pipeline.api.streams import EventStreamResponse, Streams
from ocr_pipeline.api.uploads import FIELD, Uploads
from ocr_pipeline.config import LimitSettings, Settings
from ocr_pipeline.schemas import EvaluateRequest, EvaluateResponse, JobState
from ocr_pipeline.store import Database, JobStatus, Store
from ocr_pipeline.telemetry import (
    Stopwatch,
    log_context,
    trace_id_from_header,
    track_memory,
)

logger = logging.getLogger(__name__)

MAX_SEQ = 2**63 - 1  # largest integer in SQLite


@dataclass(frozen=True, slots=True)
class Services:
    db: Database
    uploads: Uploads
    streams: Streams
    evaluation: EvaluationProcess
    limits: LimitSettings
    evaluate_turn: asyncio.Lock = field(default_factory=asyncio.Lock)


async def _services(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


ServicesDep = Annotated[Services, Depends(_services)]


def create_app(settings: Settings) -> FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        await asyncio.to_thread(
            settings.data_dir.mkdir, parents=True, exist_ok=True
        )
        db = await Database.open(settings.db_path)
        uploads = Uploads(db, settings.uploads_dir, settings.limits)
        await uploads.delete_leftovers()
        streams = Streams(db, settings.poll_interval_s, settings.keepalive_s)
        evaluation = EvaluationProcess(
            settings.limits.max_tree_nodes,
            settings.limits.max_evaluate_items,
            settings.log_level,
        )
        app.state.services = Services(
            db, uploads, streams, evaluation, settings.limits
        )
        background = [
            asyncio.create_task(streams.poll()),
            asyncio.create_task(track_memory("api")),
        ]
        try:
            yield
        finally:
            for task in background:
                task.cancel()
            await asyncio.gather(*background, return_exceptions=True)
            await evaluation.close()
            await db.close()

    app = FastAPI(title="OCR pipeline", lifespan=lifespan)
    app.add_exception_handler(ClientDisconnect, _client_disconnected)
    # `max_body_size` counts the bytes as they arrive. Without it there is no
    # limit.
    app.post(
        "/v1/jobs",
        status_code=202,
        max_body_size=settings.limits.max_upload_bytes,
        openapi_extra=_upload_docs(),
    )(create_job)
    app.get("/v1/jobs/{job_id}")(get_job)
    app.get(
        "/v1/jobs/{job_id}/events",
        status_code=200,
        response_class=EventStreamResponse,
    )(stream_events)
    app.post(
        "/evaluate",
        response_model=EvaluateResponse,
        max_body_size=settings.limits.max_evaluate_bytes,
        openapi_extra=_evaluate_docs(),
    )(evaluate)
    app.get("/metrics")(metrics)
    app.get("/healthz")(healthz)
    return app


async def _client_disconnected(request: Request, error: Exception) -> Response:
    """Nobody reads this response. Without it, the disconnect would be logged as
    our error."""
    return Response(status_code=400)


# --- Jobs ---


class JobCreated(BaseModel):
    job_id: str
    status_url: str
    events_url: str


async def create_job(request: Request, services: ServicesDep) -> JobCreated:
    """Upload one PDF or several images.

    Takes the plain request: FastAPI would read the whole body before calling
    us.
    """
    job_id = await services.uploads.receive(request)
    status_url = f"/v1/jobs/{job_id}"
    return JobCreated(
        job_id=job_id, status_url=status_url, events_url=f"{status_url}/events"
    )


async def get_job(job_id: str, services: ServicesDep) -> JobStatus:
    status = await services.db.run(Store.job_status, job_id)
    if status is None:
        raise HTTPException(404, "There is no job with this ID.")
    return status


async def stream_events(
    job_id: str,
    services: ServicesDep,
    last_event_id: Annotated[int, Header(ge=0, le=MAX_SEQ)] = 0,
) -> Response:
    """Page results as server-sent events, as soon as each page is finished."""
    status = await get_job(job_id, services)
    if (
        status.state is not JobState.PROCESSING
        and last_event_id >= status.last_seq
    ):
        # Tells a browser's EventSource to stop reconnecting.
        return Response(status_code=204)
    return EventStreamResponse(services.streams.events(status, last_event_id))


# --- Evaluation ---


async def evaluate(request: Request, services: ServicesDep) -> Response:
    """Compare a document with its ground truth: CER, WER, IoU and tree edit
    distance."""
    with log_context(
        trace_id=trace_id_from_header(request.headers.get("traceparent"))
    ):
        # The body stays in the socket until it is our turn. Several large ones
        # would add up.
        # A client that left while it waited raises ClientDisconnect as soon as
        # we start to read.
        async with services.evaluate_turn:
            try:
                async with asyncio.timeout(
                    services.limits.evaluate_body_timeout_s
                ):
                    chunks = [chunk async for chunk in request.stream()]
            except TimeoutError as error:
                raise HTTPException(
                    408, "The request body took too long to arrive."
                ) from error
            body = b"".join(chunks)
            chunks.clear()
            return await _score(services.evaluation, body)


async def _score(evaluation: EvaluationProcess, body: bytes) -> Response:
    stopwatch = Stopwatch()
    outcome = "error"
    try:
        result = await evaluation.score(body)
        outcome = "ok"
    except InvalidEvaluation as error:
        outcome = "invalid"
        raise HTTPException(422, str(error)) from error
    except EvaluationCrashed as error:
        outcome = "crashed"
        raise HTTPException(500, "The evaluation crashed.") from error
    finally:
        EVALUATE_SECONDS.labels(outcome).observe(stopwatch.seconds)
    logger.info(
        "evaluated", extra={"bytes": len(body), "duration_s": stopwatch.seconds}
    )
    return Response(result, media_type="application/json")


# --- Operations ---


async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def healthz(services: ServicesDep) -> dict[str, str]:
    await services.db.run(Store.unfinished_jobs)
    return {"status": "ok"}


# --- Documentation of the two bodies that we read ourselves ---


def _upload_docs() -> dict[str, Any]:
    files = {"type": "array", "items": {"type": "string", "format": "binary"}}
    schema = {
        "type": "object",
        "required": [FIELD],
        "properties": {FIELD: files},
    }
    return _body_docs("multipart/form-data", schema)


def _evaluate_docs() -> dict[str, Any]:
    # The models are nested inside this schema, so references need its full
    # address.
    here = (
        "#/paths/~1evaluate/post/requestBody/content/application~1json/schema"
    )
    schema = EvaluateRequest.model_json_schema(
        ref_template=here + "/$defs/{model}"
    )
    return _body_docs("application/json", schema)


def _body_docs(media_type: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "requestBody": {
            "required": True,
            "content": {media_type: {"schema": schema}},
        }
    }
