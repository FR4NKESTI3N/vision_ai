"""How well predicted boxes cover the true ones: IoU, precision and recall."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ocr_pipeline.schemas import PageResult

MATCH_IOU = 0.5  # a pair counts as found from here on
_ROWS_AT_ONCE = 64  # bounds the memory for pages with thousands of boxes

Boxes = NDArray[np.float64]  # one row per box


@dataclass(frozen=True, slots=True)
class BoxCount:
    """Sums over boxes, so that pages can be added up before dividing."""

    iou_sum: float = 0.0  # over matched pairs; a missed true box adds 0
    found: int = 0  # pairs with an IoU of at least MATCH_IOU
    true_boxes: int = 0
    predicted_boxes: int = 0

    def __add__(self, other: "BoxCount") -> "BoxCount":
        return BoxCount(
            self.iou_sum + other.iou_sum,
            self.found + other.found,
            self.true_boxes + other.true_boxes,
            self.predicted_boxes + other.predicted_boxes,
        )

    @property
    def mean(self) -> float:
        return self._share(self.iou_sum, self.true_boxes)

    @property
    def precision(self) -> float:
        return self._share(self.found, self.predicted_boxes)

    @property
    def recall(self) -> float:
        return self._share(self.found, self.true_boxes)

    def _share(self, part: float, whole: int) -> float:
        """With nothing to divide by: 1 if both sides have no boxes, otherwise
        0."""
        if whole == 0:
            return 1.0 if self.true_boxes == self.predicted_boxes else 0.0
        return part / whole


def compare_boxes(truth: PageResult, predicted: PageResult) -> BoxCount:
    """Pair the boxes one to one, highest IoU first. Block types are ignored."""
    true_boxes, predicted_boxes = _corners(truth), _corners(predicted)
    # Boxes are sorted by block ID, so their row numbers break ties by ID.
    pairs = sorted(
        _overlapping_pairs(true_boxes, predicted_boxes),
        key=lambda pair: (-pair[2], pair[0], pair[1]),
    )
    used_true: set[int] = set()
    used_predicted: set[int] = set()
    ious: list[float] = []
    for true_row, predicted_row, iou in pairs:
        if true_row not in used_true and predicted_row not in used_predicted:
            used_true.add(true_row)
            used_predicted.add(predicted_row)
            ious.append(iou)
    return BoxCount(
        iou_sum=sum(ious),
        found=sum(iou >= MATCH_IOU for iou in ious),
        true_boxes=len(true_boxes),
        predicted_boxes=len(predicted_boxes),
    )


def pairwise_iou(a: Boxes, b: Boxes) -> Boxes:
    """IoU of every box in `a` (rows) with every box in `b` (columns), as x1,
    y1, x2, y2."""
    # a[:, None] has shape (len(a), 1, 4), so NumPy pairs each of its boxes with
    # all of b.
    top_left = np.maximum(a[:, None, :2], b[:, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[:, 2:])
    overlap = np.clip(bottom_right - top_left, 0, None).prod(axis=2)
    union = _areas(a)[:, None] + _areas(b) - overlap
    # Two boxes without any area have no union. Their IoU is 0.
    return np.divide(
        overlap, union, out=np.zeros_like(overlap), where=union > 0
    )


def _areas(boxes: Boxes) -> Boxes:
    return (boxes[:, 2:] - boxes[:, :2]).prod(axis=1)


def _corners(page: PageResult) -> Boxes:
    """The page's boxes in block ID order, as x1, y1, x2, y2 in shares of the
    page size."""
    blocks = sorted(page.blocks, key=lambda block: block.block_id)
    boxes = np.array(
        [b.bbox for b in blocks if b.bbox is not None], dtype=np.float64
    )
    if not len(boxes):
        return np.empty((0, 4))
    # Width and height become the bottom right corner.
    boxes[:, 2:] += boxes[:, :2]
    size = (page.image_width, page.image_height)
    return boxes / np.array(size * 2, dtype=np.float64)


def _overlapping_pairs(
    truth: Boxes, predicted: Boxes
) -> Iterator[tuple[int, int, float]]:
    """(true row, predicted row, IoU) of every pair that overlaps."""
    for start in range(0, len(truth), _ROWS_AT_ONCE):
        iou = pairwise_iou(truth[start : start + _ROWS_AT_ONCE], predicted)
        true_rows, predicted_rows = np.nonzero(iou)
        values = iou[true_rows, predicted_rows]
        yield from zip(
            (true_rows + start).tolist(),
            predicted_rows.tolist(),
            values.tolist(),
            strict=True,
        )
