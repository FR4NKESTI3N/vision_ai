"""Deletes the uploaded files of jobs that have ended."""

import asyncio
import shutil
from pathlib import Path

from ocr_pipeline.store import Store
from ocr_pipeline.worker.database import WorkerDatabase


async def delete_upload(uploads_dir: Path, job_id: str) -> None:
    """Call this only after the end of the job is committed: before that, a
    restart needs the file.

    If it fails, or the worker dies first, the next start deletes the folder.
    """
    await asyncio.to_thread(
        shutil.rmtree, uploads_dir / job_id, ignore_errors=True
    )


async def delete_uploads_of_ended_jobs(
    db: WorkerDatabase, uploads_dir: Path
) -> None:
    """Folders without a job are not touched: the api may be about to create
    that job."""
    names = await asyncio.to_thread(
        lambda: [path.name for path in uploads_dir.iterdir()]
    )
    for job_id in await db.run(Store.ended_jobs, names):
        await delete_upload(uploads_dir, job_id)
