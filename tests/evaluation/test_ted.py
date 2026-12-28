import random
import time
from functools import cache

import pytest
from evaluation_helpers import block, html_table

from ocr_pipeline.evaluation.ted import (
    Grid,
    Node,
    approximate_distance,
    change_cost,
    compare_trees,
    grid_distance,
    page_tree,
    postorder,
    preorder,
    tree_distance,
)
from ocr_pipeline.schemas import Block

# --- Against the textbook definition ---


@cache
def textbook(a: tuple[Node, ...], b: tuple[Node, ...]) -> int:
    """Distance between two forests: delete, insert or pair the root of the last
    tree."""
    if not a or not b:
        return sum(n.weight + textbook(tuple(n.children), ()) for n in a + b)
    x, y = a[-1], b[-1]
    return min(
        textbook((*a[:-1], *x.children), b) + x.weight,
        textbook(a, (*b[:-1], *y.children)) + y.weight,
        textbook(a[:-1], b[:-1])
        + textbook(tuple(x.children), tuple(y.children))
        + change_cost(x, y),
    )


def random_blocks(rng: random.Random, most_nodes: int = 10) -> list[Block]:
    """Blocks in random order, with parents of any type. The tree has at most
    `most_nodes` nodes."""
    blocks: list[Block] = []
    nodes = 1  # the page
    target = rng.randint(1, most_nodes)
    while nodes < target:
        order = len(blocks) + 1
        parent = rng.choice([None, *(b.block_id for b in blocks)])
        if nodes + 2 <= target and rng.random() < 0.3:
            rows = [rng.randint(0, 3) for _ in range(rng.randint(0, 3))]
            text = rng.choice(
                [html_table(rows), html_table([2] * len(rows)), None]
            )
            blocks.append(block(f"b{order}", order, "table", parent, text))
            nodes += 2
        else:
            tag = rng.choice(["heading", "paragraph", "list"])
            blocks.append(block(f"b{order}", order, tag, parent))
            nodes += 1
    rng.shuffle(blocks)
    return blocks


def test_matches_the_textbook_version_and_approximation_is_never_higher() -> (
    None
):
    rng = random.Random(34)
    approximate_is_lower = 0
    for _ in range(3000):
        a, b = page_tree(random_blocks(rng)), page_tree(random_blocks(rng))
        expected = textbook((a,), (b,))
        textbook.cache_clear()
        assert tree_distance(a, b) == expected
        assert tree_distance(b, a) == expected
        assert approximate_distance(a, b) <= expected
        approximate_is_lower += approximate_distance(a, b) < expected
    assert approximate_is_lower > 0  # otherwise the check above says little


# --- Worked out by hand ---

FULL = [5] * 10  # a table of 10 rows with 5 cells

HAND_WRITTEN: dict[str, tuple[list[Block], list[Block], int]] = {
    "same page": (
        [block("h", 1, "heading"), block("p", 2, parent="h")],
        [block("h", 1, "heading"), block("p", 2, parent="h")],
        0,
    ),
    "everything missing": (  # heading, paragraph, table, 2 rows, 4 cells
        [
            block("h", 1, "heading"),
            block("p", 2),
            block("t", 3, "table", text=html_table([2, 2])),
        ],
        [],
        9,
    ),
    "heading read as a paragraph": (
        [block("h", 1, "heading")],
        [block("h", 1)],
        1,
    ),
    # One of the two is deleted and inserted again on the other side.
    "two blocks in the wrong order": (
        [
            block("a", 1, "list"),
            block("b", 2, "figure"),
            block("c", 3, "formula"),
        ],
        [
            block("a", 2, "list"),
            block("b", 1, "figure"),
            block("c", 3, "formula"),
        ],
        2,
    ),
    # Deleting the heading moves its paragraphs up to the page.
    "heading missing, its paragraphs stay": (
        [
            block("h", 1, "heading"),
            block("p", 2, parent="h"),
            block("q", 3, parent="h"),
        ],
        [block("p", 2), block("q", 3)],
        1,
    ),
    "one cell missing": (
        [block("t", 1, "table", text=html_table(FULL))],
        [block("t", 1, "table", text=html_table([5] * 6 + [4] + [5] * 3))],
        1,
    ),
    "one row missing": (  # the row and its 5 cells
        [block("t", 1, "table", text=html_table(FULL))],
        [block("t", 1, "table", text=html_table([5] * 9))],
        6,
    ),
    "one column missing": (
        [block("t", 1, "table", text=html_table(FULL))],
        [block("t", 1, "table", text=html_table([4] * 10))],
        10,
    ),
    "table read as a paragraph": (  # the type, 10 rows, 50 cells
        [block("t", 1, "table", text=html_table(FULL))],
        [block("t", 1, "paragraph", text="x")],
        61,
    ),
    "table without its text, as on a degraded page": (  # 10 rows, 50 cells
        [block("t", 1, "table", text=html_table(FULL))],
        [block("t", 1, "table")],
        60,
    ),
    # Its table node is deleted and inserted again.
    "nested table next to the outer one": (
        [
            block("outer", 1, "table", text=html_table([3] * 4)),
            block(
                "inner", 2, "table", parent="outer", text=html_table([3] * 5)
            ),
        ],
        [
            block("outer", 1, "table", text=html_table([3] * 4)),
            block("inner", 2, "table", text=html_table([3] * 5)),
        ],
        2,
    ),
    "nested table missing": (  # the table, 5 rows, 15 cells
        [
            block("outer", 1, "table", text=html_table([3] * 4)),
            block(
                "inner", 2, "table", parent="outer", text=html_table([3] * 5)
            ),
        ],
        [block("outer", 1, "table", text=html_table([3] * 4))],
        21,
    ),
}


@pytest.mark.parametrize("name", HAND_WRITTEN)
def test_hand_written_trees(name: str) -> None:
    truth, predicted, distance = HAND_WRITTEN[name]
    assert tree_distance(page_tree(truth), page_tree(predicted)) == distance


def test_score_when_one_cell_is_missing() -> None:
    def tree(rows: list[int]) -> Node:
        return page_tree(
            [
                block("h", 1, "heading"),
                block("p", 2, parent="h"),
                block("t", 3, "table", parent="h", text=html_table(rows)),
            ]
        )

    diff = compare_trees(tree([2, 2]), tree([1, 2]), max_nodes=500)
    assert (diff.distance, diff.weight, diff.exact) == (1, 19, True)
    assert diff.score == pytest.approx(18 / 19)


# --- The tree ---


def test_children_follow_reading_order_and_the_grid_comes_first() -> None:
    root = page_tree(
        [
            block("late", 4, "footer"),
            block("t", 1, "table", text=html_table([2, 1])),
            block("inner", 3, "list", parent="t"),
            block("first", 2, "caption", parent="t"),
        ]
    )
    labels = ["page", "table", (2, 1), "caption", "list", "footer"]
    assert [node.label for node in preorder(root)] == labels
    assert [node.label for node in postorder(root)] == [
        (2, 1),
        "caption",
        "list",
        "table",
        "footer",
        "page",
    ]
    assert [node.weight for node in preorder(root)] == [1, 1, 5, 1, 1, 1]


def test_very_deep_page_does_not_hit_the_recursion_limit() -> None:
    blocks = [block("b0", 1)]
    blocks += [
        block(f"b{i}", i + 1, parent=f"b{i - 1}") for i in range(1, 3000)
    ]
    assert len(postorder(page_tree(blocks))) == 3001


# --- Grids ---


def brute_force_grid_distance(a: Grid, b: Grid) -> int:
    """Try every choice for the last row of each grid."""
    if not a or not b:
        return len(a + b) + sum(a + b)
    return min(
        brute_force_grid_distance(a[:-1], b) + 1 + a[-1],
        brute_force_grid_distance(a, b[:-1]) + 1 + b[-1],
        brute_force_grid_distance(a[:-1], b[:-1]) + abs(a[-1] - b[-1]),
    )


def test_grid_distance_matches_brute_force() -> None:
    rng = random.Random(11)

    def grid() -> Grid:
        rows = rng.randint(0, 5)
        if rng.random() < 0.5:
            return (rng.randint(0, 5),) * rows
        return tuple(rng.randint(0, 5) for _ in range(rows))

    for _ in range(2000):
        a, b = grid(), grid()
        assert grid_distance(a, b) == brute_force_grid_distance(a, b), (a, b)


# --- The size limit ---


def test_size_limit_counts_all_nodes_on_either_side() -> None:
    small = page_tree([])
    # 4 nodes.
    large = page_tree(
        [block("p", 1), block("t", 2, "table", text=html_table([2]))]
    )
    assert compare_trees(small, large, max_nodes=4).exact
    assert not compare_trees(small, large, max_nodes=3).exact
    assert not compare_trees(large, small, max_nodes=3).exact
    assert compare_trees(large, small, max_nodes=3).distance == 5


def test_approximate_score_is_between_the_exact_one_and_1() -> None:
    truth = [
        block("h", 1, "heading"),
        block("p", 2, parent="h"),
        block("q", 3, "list"),
    ]
    predicted = [
        block("h", 1, "heading"),
        block("p", 2),
        block("q", 3, "list", parent="h"),
    ]
    a, b = page_tree(truth), page_tree(predicted)
    exact, rough = compare_trees(a, b, 500), compare_trees(a, b, 1)
    assert exact.score <= rough.score < 1
    assert not rough.exact


def test_approximate_distance_needs_both_orders() -> None:
    # A paragraph moves below the heading. The list with parents first stays the
    # same.
    a = page_tree(
        [block("h", 1, "heading"), block("l", 2, "list", "h"), block("p", 3)]
    )
    b = page_tree(
        [
            block("h", 1, "heading"),
            block("l", 2, "list", "h"),
            block("p", 3, parent="h"),
        ]
    )
    assert [n.label for n in preorder(a)] == [n.label for n in preorder(b)]
    assert approximate_distance(a, b) == 2
    # A list moves below the heading after it. The list with children first
    # stays the same.
    a = page_tree([block("l", 1, "list"), block("h", 2, "heading")])
    b = page_tree([block("h", 1, "heading"), block("l", 2, "list", "h")])
    assert [n.label for n in postorder(a)] == [n.label for n in postorder(b)]
    assert approximate_distance(a, b) == 2


def test_50_nodes_take_less_than_100_ms() -> None:
    def tree(shift: int) -> Node:
        blocks = [block("title", 1, "title")]
        heading = "title"
        for i in range(2, 50):
            is_heading = (i + shift) % 6 == 0
            tag = (
                "heading"
                if is_heading
                else ["paragraph", "list", "figure"][i % 3]
            )
            blocks.append(
                block(f"b{i}", i, tag, "title" if is_heading else heading)
            )
            heading = f"b{i}" if is_heading else heading
        return page_tree(blocks)

    a, b = tree(0), tree(1)
    assert len(postorder(a)) == 50
    start = time.perf_counter()
    assert tree_distance(a, b) > 0
    assert time.perf_counter() - start < 0.1
