"""Tree edit distance between two pages: how much their block structure differs.

A page becomes an ordered tree: a page node, then the blocks below their
parents, in reading order. A table has one extra first child, the grid, which
stands for all its rows and cells.

Costs:
- insert or delete a node: its weight. A grid weighs its rows plus its cells,
  any other node 1.
- change the type of a block: 1.
- turn one grid into another: the number of rows and cells that differ.
- turn a grid into a block: as much as deleting one and inserting the other, so
  it never pays.

The algorithm is from Zhang and Shasha, "Simple fast algorithms for the editing
distance between trees and related problems" (1989).
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise

from ocr_pipeline.evaluation.tables import parse_table
from ocr_pipeline.schemas import Block, LayoutTag

Grid = tuple[int, ...]  # the number of cells in each row


# eq=False: nodes are dictionary keys, by identity.
@dataclass(eq=False, slots=True)
class Node:
    label: str | Grid
    weight: int = 1
    children: list["Node"] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TreeDiff:
    """Distance and total weight of both trees, so that pages can be added up
    before dividing."""

    distance: int = 0
    weight: int = 0
    exact: bool = True

    def __add__(self, other: "TreeDiff") -> "TreeDiff":
        return TreeDiff(
            self.distance + other.distance,
            self.weight + other.weight,
            self.exact and other.exact,
        )

    @property
    def score(self) -> float:
        """1 for equal trees. Never below 0, because deleting and inserting
        everything costs exactly the total weight."""
        return 1 - self.distance / self.weight if self.weight else 1.0


def compare_trees(truth: Node, predicted: Node, max_nodes: int) -> TreeDiff:
    """Exact up to `max_nodes` nodes on both sides, approximate above, to bound
    the memory."""
    a, b = postorder(truth), postorder(predicted)
    weight = sum(node.weight for node in a) + sum(node.weight for node in b)
    if max(len(a), len(b)) > max_nodes:
        return TreeDiff(
            approximate_distance(truth, predicted), weight, exact=False
        )
    return TreeDiff(tree_distance(truth, predicted), weight)


# --- Building the tree ---


def page_tree(blocks: Iterable[Block]) -> Node:
    """Every parent must be on the page, without circles."""
    ordered = sorted(blocks, key=lambda block: block.reading_order)
    nodes = {block.block_id: _block_node(block) for block in ordered}
    root = Node("page")
    for block in ordered:
        parent = root if block.parent is None else nodes[block.parent]
        parent.children.append(nodes[block.block_id])
    return root


def _block_node(block: Block) -> Node:
    if block.layout_tag != LayoutTag.TABLE:
        return Node(block.layout_tag)
    grid = tuple(len(row) for row in parse_table(block.text) or [])
    return Node(
        block.layout_tag, children=[Node(grid, weight=len(grid) + sum(grid))]
    )


def preorder(root: Node) -> list[Node]:
    """Parents before children. A loop, because a page can be nested deeper than
    Python's stack."""
    nodes, stack = [], [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(reversed(node.children))
    return nodes


def postorder(root: Node) -> list[Node]:
    """Children before parents."""
    nodes, stack = [], [root]
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(node.children)
    nodes.reverse()  # it was parents first, last child first
    return nodes


# --- Costs ---


def change_cost(a: Node, b: Node) -> int:
    if a.label == b.label:
        return 0
    if isinstance(a.label, tuple) and isinstance(b.label, tuple):
        return grid_distance(a.label, b.label)
    if isinstance(a.label, tuple) or isinstance(b.label, tuple):
        return a.weight + b.weight
    return 1


def grid_distance(a: Grid, b: Grid) -> int:
    """The number of rows and cells to add or remove to turn one grid into the
    other."""
    if len(set(a)) <= 1 and len(set(b)) <= 1:  # every row has the same length
        tall, short = (a, b) if len(a) >= len(b) else (b, a)
        if not short:
            return len(tall) + sum(tall)
        extra_rows = len(tall) - len(short)
        return len(short) * abs(tall[0] - short[0]) + extra_rows * (1 + tall[0])
    return sequence_distance(
        a,
        b,
        weight=lambda cells: 1 + cells,
        change=lambda cells, other: abs(cells - other),
    )


def sequence_distance[T](
    a: Sequence[T],
    b: Sequence[T],
    weight: Callable[[T], int],
    change: Callable[[T, T], int],
) -> int:
    """Ordinary edit distance between two lists. Keeps only the previous line of
    the table."""
    b_weights = [weight(item) for item in b]
    # line[y]: from the items of `a` so far to the first y items of `b`.
    line = [0]
    for w in b_weights:
        line.append(line[-1] + w)
    for item in a:
        item_weight = weight(item)
        above = line
        cost = above[0] + item_weight
        line = [cost]
        for other, other_weight, (before_both, up) in zip(
            b, b_weights, pairwise(above), strict=True
        ):
            cost = min(
                up + item_weight,  # delete item
                cost + other_weight,  # insert other
                before_both + change(item, other),
            )
            line.append(cost)
    return line[-1]


# --- Exact distance: Zhang-Shasha ---


class _IndexedTree:
    """A tree as lists, in postorder. A subtree is then a slice that ends at its
    root."""

    def __init__(self, root: Node) -> None:
        self.nodes = postorder(root)
        self.weights = [node.weight for node in self.nodes]
        # first[i]: where the subtree of node i starts, which is its leftmost
        # leaf.
        self.first: list[int] = []
        position: dict[Node, int] = {}
        for i, node in enumerate(self.nodes):
            position[node] = i
            self.first.append(
                self.first[position[node.children[0]]] if node.children else i
            )
        # Nodes with the same leftmost leaf form a path. Its top node is a key
        # root: comparing its subtree also gives the distances for all others on
        # the path.
        self.key_roots = sorted(
            {first: i for i, first in enumerate(self.first)}.values()
        )


def tree_distance(truth: Node, predicted: Node) -> int:
    """The lowest total cost to turn one tree into the other.

    For n and m nodes: time O(n * m * min(depth, leaves) * min(depth, leaves)),
    memory O(n * m).
    """
    a, b = _IndexedTree(truth), _IndexedTree(predicted)
    # distances[x][y]: between the subtree of x and the subtree of y.
    distances = [[0] * len(b.nodes) for _ in a.nodes]
    # Key roots are in postorder, so smaller subtrees are ready before a larger
    # one needs them.
    for i in a.key_roots:
        for j in b.key_roots:
            _compare_subtrees(a, b, i, j, distances)
    return distances[-1][-1]


def _compare_subtrees(
    a: _IndexedTree, b: _IndexedTree, i: int, j: int, distances: list[list[int]]
) -> None:
    """Fill in `distances` for every pair of nodes on the leftmost paths of i
    and j."""
    a_start, b_start = a.first[i], b.first[j]
    # For each y: its position, its weight, and how many nodes come before its
    # subtree.
    columns = [
        (y, b.weights[y], b.first[y] - b_start) for y in range(b_start, j + 1)
    ]

    # forest[r][c]: between the first r nodes of subtree i and the first c nodes
    # of subtree j.
    # Such a slice of a postorder list is a row of trees, a forest.
    line = [0]
    for _, y_weight, _ in columns:
        line.append(line[-1] + y_weight)
    forest = [line]

    for x in range(a_start, i + 1):
        x_weight = a.weights[x]
        x_distances = distances[x]
        x_before = a.first[x] - a_start  # nodes before the subtree of x
        before = forest[x_before]
        above = line
        cost = above[0] + x_weight
        line = [cost]
        for column, (y, y_weight, y_before) in enumerate(columns):
            delete_x = above[column + 1] + x_weight
            # `cost` is still the one of the previous column.
            insert_y = cost + y_weight
            if x_before == 0 and y_before == 0:
                # Both forests are single trees, with x and y as their roots.
                pair = above[column] + change_cost(a.nodes[x], b.nodes[y])
                cost = x_distances[y] = min(delete_x, insert_y, pair)
            else:
                # Pair the subtrees of x and y, already compared, and what comes
                # before them.
                pair = before[y_before] + x_distances[y]
                cost = min(delete_x, insert_y, pair)
            line.append(cost)
        forest.append(line)


# --- Approximate distance, for very large trees ---


def approximate_distance(truth: Node, predicted: Node) -> int:
    """Edit distance of the trees written as flat lists. Never above the tree
    distance.

    Any way to edit the tree also edits its flat lists at the same cost, but
    lists allow more. Memory O(n + m).

    Only added to handle a case with unexpectedly large no of nodes. eg: 1 page
    where 1 word == 1 block/node.
    """
    return max(
        sequence_distance(
            order(truth),
            order(predicted),
            weight=lambda node: node.weight,
            change=change_cost,
        )
        for order in (preorder, postorder)
    )
