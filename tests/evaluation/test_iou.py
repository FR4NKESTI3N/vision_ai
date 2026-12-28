import random

import numpy as np
import pytest
from evaluation_helpers import block, page

from ocr_pipeline.evaluation.iou import BoxCount, compare_boxes, pairwise_iou
from ocr_pipeline.schemas import BBox, PageResult


def boxes(*items: BBox, size: tuple[int, int] = (100, 100)) -> PageResult:
    blocks = [block(f"b{i}", i, bbox=bbox) for i, bbox in enumerate(items, 1)]
    return page(*blocks, size=size)


def test_iou_by_hand() -> None:
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array(
        [
            [0, 0, 10, 10],  # the same
            [5, 0, 15, 10],  # 50 shared, 150 together
            [2, 2, 4, 7],  # inside: 10 of 100
            [10, 0, 20, 10],  # touching
            [30, 30, 40, 40],  # apart in both directions
            [5, 5, 5, 5],  # no area
        ],
        dtype=float,
    )
    assert pairwise_iou(a, b)[0].tolist() == pytest.approx(
        [1, 1 / 3, 0.1, 0, 0, 0]
    )


def test_boxes_without_area_do_not_divide_by_zero() -> None:
    empty = boxes((5, 5, 0, 0))
    assert compare_boxes(empty, empty) == BoxCount(0, 0, 1, 1)


def test_different_image_sizes_are_scaled() -> None:
    count = compare_boxes(
        boxes((10, 20, 30, 40), size=(100, 200)),
        boxes((20, 40, 60, 80), size=(200, 400)),
    )
    assert (count.mean, count.precision, count.recall) == (
        pytest.approx(1),
        1,
        1,
    )


def test_missed_and_extra_boxes() -> None:
    truth = boxes((0, 0, 10, 10), (50, 50, 10, 10))
    predicted = boxes((0, 0, 10, 8), (20, 20, 5, 5), (80, 80, 5, 5))
    count = compare_boxes(truth, predicted)
    assert count.mean == pytest.approx(0.8 / 2)
    assert count.precision == pytest.approx(1 / 3)
    assert count.recall == 0.5


def test_each_box_is_used_once_and_the_best_pair_comes_first() -> None:
    truth = boxes((0, 0, 10, 10), (0, 0, 10, 9))
    predicted = boxes((0, 0, 10, 9))
    # The second true box fits exactly, so the first one is a miss although it
    # overlaps by 0.9.
    assert compare_boxes(truth, predicted) == BoxCount(1, 1, 2, 1)


def test_result_does_not_depend_on_the_order_of_the_blocks() -> None:
    rng = random.Random(41)
    for _ in range(200):
        # A coarse grid gives many equal IoUs.
        truth, predicted = (
            [
                block(
                    f"b{i}",
                    i,
                    bbox=(rng.randint(0, 3), rng.randint(0, 3), 2, 2),
                )
                for i in range(1, 9)
            ]
            for _ in range(2)
        )
        expected = compare_boxes(page(*truth), page(*predicted))
        rng.shuffle(truth)
        rng.shuffle(predicted)
        assert compare_boxes(page(*truth), page(*predicted)) == expected


def test_blocks_without_a_box_are_left_out() -> None:
    truth = page(block("a", 1, bbox=(0, 0, 5, 5)), block("b", 2))
    predicted = page(
        block("a", 1), block("b", 2), block("c", 3, bbox=(0, 0, 5, 5))
    )
    assert compare_boxes(truth, predicted) == BoxCount(1, 1, 1, 1)


def test_pages_without_boxes() -> None:
    nothing, one = page(size=None), boxes((0, 0, 5, 5))
    both_empty = compare_boxes(nothing, nothing)
    assert (both_empty.mean, both_empty.precision, both_empty.recall) == (
        1,
        1,
        1,
    )
    for count in (compare_boxes(nothing, one), compare_boxes(one, nothing)):
        assert (count.mean, count.precision, count.recall) == (0, 0, 0)


def test_equal_boxes_never_score_above_1() -> None:
    rng = random.Random(1)
    same = boxes(
        *((rng.random() * 90, rng.random() * 90, 7.3, 1.1) for _ in range(300))
    )
    count = compare_boxes(same, same)
    assert count.mean <= 1
    assert (count.mean, count.recall) == (1, 1)
    assert count.true_boxes == 300  # more than one round of _ROWS_AT_ONCE
