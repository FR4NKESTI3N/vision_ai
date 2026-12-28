"""Receives uploads and writes them straight to the shared volume."""

import asyncio
import logging
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import BinaryIO

from fastapi import HTTPException, Request
from python_multipart.exceptions import FormParserError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.requests import ClientDisconnect

from ocr_pipeline.api.metrics import UPLOADS
from ocr_pipeline.config import LimitSettings
from ocr_pipeline.store import Database, NewJob, Store, StoredFile
from ocr_pipeline.telemetry import log_context, trace_id_from_header

logger = logging.getLogger(__name__)

FIELD = "files"
MAX_NAME_CHARS = 255
# Each upload that is being read needs up to 1 MB: one block that is being
# written, the next one that waits in uvicorn, and the allocator's overhead.
# More uploads wait, mostly in their sockets.
MAX_READ_AT_ONCE = 50
# File data that is written but not yet on the disk counts towards the
# container's memory limit, and Linux cannot free it. A fast client fills that
# memory quicker than the disk empties it, and the api would be killed. So each
# upload has at most this much of it.
SYNC_EVERY_BYTES = 1024 * 1024
# A client that vanished without closing its connection would otherwise hold its
# place forever.
MAX_SILENCE_S = 60.0

_OUTCOMES = {
    408: "timed_out",
    413: "too_large",
    422: "invalid",
    429: "queue_full",
}


class InvalidUpload(ValueError):
    """The message is safe to show the client."""


class Uploads:
    """An upload is written to `<job_id>.part/`, which is renamed when it is
    complete.

    The job row comes last, so a job always has its files.
    """

    def __init__(
        self, db: Database, folder: Path, limits: LimitSettings
    ) -> None:
        self._db = db
        self._folder = folder
        self._limits = limits
        self._reading = asyncio.Semaphore(MAX_READ_AT_ONCE)

    async def delete_leftovers(self) -> None:
        """Delete folders without a job, left by a crash. Only before the first
        upload."""
        folders = await asyncio.to_thread(_list_folder, self._folder)
        known = await self._db.run(
            Store.known_jobs, [folder.name for folder in folders]
        )
        for folder in folders:
            # `<job_id>.part` is not a job ID, so it goes too.
            if folder.name not in known:
                await asyncio.to_thread(
                    shutil.rmtree, folder, ignore_errors=True
                )

    async def receive(self, request: Request) -> str:
        """Save the files and create the job. Returns the job ID.

        The route's `max_body_size` stops the stream with a 413 when the upload
        gets too large.
        """
        job_id = uuid.uuid4().hex
        trace_id = trace_id_from_header(request.headers.get("traceparent"))
        outcome = "error"
        with log_context(trace_id=trace_id, job_id=job_id):
            try:
                await self._receive(request, job_id, trace_id)
                outcome = "accepted"
            except HTTPException as error:
                outcome = _OUTCOMES[error.status_code]
                logger.warning("upload refused", extra={"reason": error.detail})
                raise
            except ClientDisconnect:
                outcome = "disconnected"
                logger.warning("client disconnected during the upload")
                raise
            finally:
                UPLOADS.labels(outcome).inc()
        return job_id

    async def _receive(
        self, request: Request, job_id: str, trace_id: str
    ) -> None:
        folder = self._folder / job_id
        async with self._reading:
            # Before the body is read. Other uploads in progress are not
            # counted, so the total can go over the limit, but by less than
            # MAX_READ_AT_ONCE.
            unfinished = await self._db.run(Store.unfinished_jobs)
            if unfinished >= self._limits.max_unfinished_jobs:
                raise HTTPException(
                    429,
                    "Too many unfinished jobs. Try again later.",
                    headers={"Retry-After": str(self._limits.retry_after_s)},
                )
            names = await self._save_files(request, folder)
            files = [
                StoredFile(name, str(folder / stored_name(index)))
                for index, name in enumerate(names)
            ]
            try:
                await self._db.run(
                    Store.create_job,
                    NewJob(job_id, trace_id, files),
                    now=time.time(),
                )
            except Exception:
                # Not when cancelled: the job may still be created then. If it
                # is not, the next start deletes the folder.
                await asyncio.to_thread(
                    shutil.rmtree, folder, ignore_errors=True
                )
                raise
        logger.info("job created", extra={"files": len(files)})

    async def _save_files(self, request: Request, folder: Path) -> list[str]:
        """Returns the original file names."""
        partial = folder.with_name(f"{folder.name}.part")
        try:
            # Everything that touches the disk runs in a thread, also the
            # parser: it writes.
            form = await asyncio.to_thread(
                FormWriter,
                request.headers.get("content-type"),
                partial,
                # Each file has at least one page.
                max_files=self._limits.max_pages_per_job,
            )
            try:
                await self._write_body(request, form)
                names = await asyncio.to_thread(form.finish)
                await asyncio.to_thread(partial.rename, folder)
            except BaseException:
                await asyncio.to_thread(form.discard)
                raise
        except InvalidUpload as error:
            raise HTTPException(422, str(error)) from error
        return names

    async def _write_body(self, request: Request, form: "FormWriter") -> None:
        clock = asyncio.get_running_loop().time
        try:
            async with asyncio.timeout(MAX_SILENCE_S) as silence:
                async for chunk in request.stream():
                    await asyncio.to_thread(form.write, chunk)
                    silence.reschedule(clock() + MAX_SILENCE_S)
        except TimeoutError as error:
            raise HTTPException(408, "The upload stopped arriving.") from error


class FormWriter:
    """Writes the files of a multipart form to a new folder while the form
    arrives.

    Starlette's own parser saves uploads as temporary files first. That would
    write every file twice, and in a container `/tmp` can be memory. Blocking
    code: call it in a thread.
    """

    def __init__(
        self, content_type: str | None, folder: Path, max_files: int
    ) -> None:
        media_type, options = parse_options_header(content_type)
        if media_type != b"multipart/form-data" or not options.get(b"boundary"):
            raise InvalidUpload(
                "Send multipart/form-data with the document in field "
                f"{FIELD!r}."
            )
        try:
            # Limits the headers of each part to 8 lines of 4 KB.
            self._parser = MultipartParser(
                options[b"boundary"],
                {
                    "on_part_begin": self._on_part_begin,
                    "on_header_field": self._on_header_field,
                    "on_header_value": self._on_header_value,
                    "on_header_end": self._on_header_end,
                    "on_headers_finished": self._on_headers_finished,
                    "on_part_data": self._on_part_data,
                    "on_part_end": self._on_part_end,
                    "on_end": self._on_end,
                },
            )
        except FormParserError as error:
            raise InvalidUpload("The form boundary is invalid.") from error
        self._folder = folder
        self._max_files = max_files
        self._names: list[str] = []
        self._pdfs = 0
        self._file: BinaryIO | None = None
        self._unsynced = 0
        self._complete = False
        self._header_name = b""
        self._header_value = b""
        self._disposition = b""
        folder.mkdir()

    def write(self, chunk: bytes) -> None:
        try:
            self._parser.write(chunk)
        except FormParserError as error:
            raise InvalidUpload("The form data is invalid.") from error

    def finish(self) -> list[str]:
        """Check the form as a whole. Returns the original file names in
        order."""
        if not self._complete:
            raise InvalidUpload("The form data is incomplete.")
        if not self._names:
            raise InvalidUpload(f"There is no file in field {FIELD!r}.")
        if self._pdfs and len(self._names) > 1:
            raise InvalidUpload(
                "Send one PDF or several images, not a PDF with other files."
            )
        return self._names

    def discard(self) -> None:
        if self._file:
            self._file.close()
        shutil.rmtree(self._folder, ignore_errors=True)

    # --- Called by the parser. Data arrives in pieces of any size. ---

    def _on_part_begin(self) -> None:
        self._disposition = b""

    def _on_header_field(self, data: bytes, start: int, end: int) -> None:
        self._header_name += data[start:end]

    def _on_header_value(self, data: bytes, start: int, end: int) -> None:
        self._header_value += data[start:end]

    def _on_header_end(self) -> None:
        if self._header_name.lower() == b"content-disposition":
            self._disposition = self._header_value
        self._header_name = self._header_value = b""

    def _on_headers_finished(self) -> None:
        _, options = parse_options_header(self._disposition)
        field = options.get(b"name", b"").decode(errors="replace")
        if field != FIELD:
            raise InvalidUpload(
                f"Unexpected field {field[:60]!r}. Only {FIELD!r} is allowed."
            )
        if b"filename" not in options:
            raise InvalidUpload(
                f"Field {FIELD!r} must be a file with a file name."
            )
        if len(self._names) == self._max_files:
            raise InvalidUpload(
                f"A job can have at most {self._max_files} files."
            )
        # The client's name is only kept as text. It is never part of a path.
        self._file = (self._folder / stored_name(len(self._names))).open("w+b")
        self._names.append(
            options[b"filename"].decode(errors="replace")[:MAX_NAME_CHARS]
        )

    def _on_part_data(self, data: bytes, start: int, end: int) -> None:
        assert self._file
        self._file.write(memoryview(data)[start:end])
        self._unsynced += end - start
        if self._unsynced >= SYNC_EVERY_BYTES:
            self._sync()

    def _sync(self) -> None:
        """Wait until the disk has everything written so far."""
        assert self._file
        self._file.flush()
        os.fsync(self._file.fileno())
        self._unsynced = 0

    def _on_part_end(self) -> None:
        assert self._file
        self._sync()  # also small files, because many of them add up
        self._file.seek(0)
        beginning = self._file.read(1024)
        self._file.close()
        if not beginning:
            raise InvalidUpload(f"File {self._names[-1]!r} is empty.")
        # The same check as in documents/render.py.
        self._pdfs += b"%PDF-" in beginning

    def _on_end(self) -> None:
        self._complete = True


def stored_name(index: int) -> str:
    return f"file-{index}"


def _list_folder(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    return list(folder.iterdir())
