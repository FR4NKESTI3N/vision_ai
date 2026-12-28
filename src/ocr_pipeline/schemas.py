"""Data formats shared by the services: page results, stream events and model
API messages."""

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field

# x, y, width, height in pxls.
BBox = tuple[float, float, float, float]


class Stage(StrEnum):
    LAYOUT = "layout"
    VLM = "vlm"


class PageState(StrEnum):
    WAITING_LAYOUT = "waiting_layout"
    WAITING_VLM = "waiting_vlm"
    DONE = "done"
    DEGRADED = "degraded"  # layout worked but VLM failed.
    FAILED = "failed"


FinalStatus = Literal["done", "degraded", "failed"]


class JobState(StrEnum):
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class LayoutTag(StrEnum):
    """Block types we know. A model may send others, so results store plain
    strings."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    FORMULA = "formula"
    HEADER = "header"
    FOOTER = "footer"
    FOOTNOTE = "footnote"


# --- Page results (also the format of ground truth and of /evaluate input) ---


class Block(BaseModel):
    block_id: str
    layout_tag: str
    reading_order: int = Field(ge=1)
    bbox: BBox | None = None  # None: the VLM found a block that layout missed
    parent: str | None = None
    text: str | None = (
        None  # tables are an HTML <table>; None on degraded pages
    )


class KeyValue(BaseModel):
    key: str
    value: str


class PageResult(BaseModel):
    page_num: int = Field(ge=1)
    status: FinalStatus = "done"
    confidence: Literal["high", "low"] = "high"
    image_width: int | None = None
    image_height: int | None = None
    blocks: list[Block] = []
    key_values: list[KeyValue] = []


class Document(BaseModel):
    pages: list[PageResult]


# --- Stream events ---


class EventType(StrEnum):
    STREAM_STARTED = "stream_started"
    PAGE_COMPLETED = "page_completed"
    JOB_COMPLETED = "job_completed"
    JOB_FAILED = "job_failed"


# --- Model APIs ---


class LayoutBlock(BaseModel):
    block_id: str
    layout_tag: str
    bbox: BBox
    reading_order: int = Field(ge=1)


class LayoutResponse(BaseModel):
    blocks: list[LayoutBlock]


class LayoutResult(BaseModel):
    """What we save after the layout stage: the model's answer plus the image
    size."""

    image_width: int
    image_height: int
    blocks: list[LayoutBlock]


class VlmBlockText(BaseModel):
    block_id: str
    text: str  # tables are markdown


class VlmExtraBlock(BaseModel):
    """A block the VLM saw but layout missed. It has a place in the order but
    no box."""

    after: (
        str | None
    )  # block_id of the block before it; None means first on the page
    layout_tag: str
    text: str


class VlmResponse(BaseModel):
    blocks: list[VlmBlockText]
    extra_blocks: list[VlmExtraBlock] = []
    key_values: list[KeyValue] = []


# Request headers sent with every model call.
HEADER_JOB_ID = "X-Job-Id"
HEADER_FILE_NAME = "X-File-Name"  # percent-encoded UTF-8
HEADER_FILE_PAGE = "X-File-Page"  # page inside that file, from 1
HEADER_PAGE_NUM = "X-Page-Num"  # page inside the job, from 1
HEADER_IDEMPOTENCY_KEY = "Idempotency-Key"  # "<job_id>:<page_num>:<stage>"
HEADER_TRACEPARENT = "traceparent"


# --- Evaluation ---


class IouScore(BaseModel):
    mean: Annotated[float, Field(ge=0, le=1)]
    precision: Annotated[float, Field(ge=0, le=1)]
    recall: Annotated[float, Field(ge=0, le=1)]


class TedScore(BaseModel):
    distance: int
    score: float
    exact: bool


class Scores(BaseModel):
    cer: float
    wer: float
    iou: IouScore
    ted: TedScore


class PageScores(Scores):
    page_num: int


class EvaluateRequest(BaseModel):
    output: Document
    ground_truth: Document


class EvaluateResponse(BaseModel):
    document: Scores
    pages: list[PageScores]
