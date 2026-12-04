"""Cells: each class cut into the smallest compact groups of rows a test makes sense on.

The cells are the units every defect is counted on (src.quality). They
are as small as min_rows allows, the fewest rows on which a test of a
share reaches the power asked, so that a defect touching a share of a
cell's rows is not diluted in a larger group; the regions the report
merges them into set its granularity, large where a class is uniform,
small where it is not.

The rows of a class are its distinct rows, each counted once whatever
its copies in the CSV: the copies are a defect of their own
(duplicates), and no measure of a cell weighs them. A class is read on a
uniform sample of its rows in two halves (graph.sample_halves, stage
cells): half A builds the structure, and its rows never judge it. The
Ward tree is built on the rows of A, and the cut counts them. The tree
is cut from the root: a node is split into its two children while it
holds rows enough for two cells; a child with too few rows to be tested
is no cell, its rows joining the nearest cell under its sibling, in the
same branch. Every row outside A joins the cell of its nearest row of A
(nearest_rows). A class with too few rows read for two halves of two
cells is not cut (stage cells): one cell, judged on all its rows.

The cut is the tree of the cells (CellTree): sibling cells are the most
alike, so the report merges cells up this tree where no verdict of A
contradicts another (merge_nodes).
"""

from __future__ import annotations

__all__ = [
    "CellTree",
    "WardTree",
    "class_cells",
    "merge_nodes",
    "nearest_rows",
    "ward_tree",
]

from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import fisher_exact
from sklearn.neighbors import NearestNeighbors

_NEAREST_ROWS = 100_000  # rows whose nearest sampled row is searched at once


@dataclass(frozen=True)
class WardTree:
    """The merges of a Ward tree, in scipy's numbering.

    Node i < n is row i; node n + j is the cluster made by merge j.

    Attributes:
        children: The two nodes each merge joins, shape (n - 1, 2),
            int64; a merge comes after the merges of its children.
        heights: The height of each merge, sqrt(2 Δ) with Δ the
            increase of the within-cluster sum of squares
            (scipy's convention), shape (n - 1,), ascending.
    """

    children: np.ndarray
    heights: np.ndarray


@dataclass(frozen=True)
class CellTree:
    """The cut of a class's Ward tree: its nodes down to the cells.

    Nodes are in pre-order, the left child first, so a parent comes
    before its children and the cells come in order 0, 1, ...; every
    internal node has two children.

    Attributes:
        parent: The parent of each node, -1 at the root, shape (k,),
            int64.
        cell: The cell of each leaf, 0.. in pre-order; -1 at an
            internal node. Shape (k,), int64.
    """

    parent: np.ndarray
    cell: np.ndarray


def ward_tree(X: np.ndarray) -> WardTree:
    """Build the Ward tree of the rows.

    Merging clusters a and b costs Δ = n_a n_b / (n_a + n_b) ·
    ||c_a - c_b||², with n the rows and c the centroid of a cluster.
    Built by the nearest-neighbour chain on the centroids
    (memory O(n d)); Ward is reducible, so sorting the merges by height
    (stably: the chain keeps a child's merge before its parent's) gives
    a valid order.

    Args:
        X: The points, shape (n, d), n >= 1.

    Returns:
        The tree; no merge when n = 1.
    """
    centers = np.array(X, dtype=np.float64)
    n = len(centers)
    mass = np.ones(n)  # the rows of each cluster
    if n < 2:
        return WardTree(np.empty((0, 2), dtype=np.int64), np.empty(0))
    slot = np.arange(n)  # the row whose position a cluster holds
    alive = np.ones(n, dtype=bool)
    made = np.zeros(n)  # the height of the merge that made each row's cluster
    pairs, heights, chain = [], [], []
    remaining = n
    while remaining > 1:
        if 2 * remaining < len(centers) and len(centers) > 256:
            # Keep only the live clusters: the scans below cost their count.
            keep = np.flatnonzero(alive)
            position = np.full(len(centers), -1)
            position[keep] = np.arange(len(keep))
            centers, mass, slot = centers[keep], mass[keep], slot[keep]
            alive = np.ones(len(keep), dtype=bool)
            chain = [int(position[c]) for c in chain]
        if not chain:
            chain.append(int(np.flatnonzero(alive)[0]))
        a = chain[-1]
        cost = _squared_distances(centers, a) * (mass * mass[a] / (mass + mass[a]))
        cost[~alive] = np.inf
        cost[a] = np.inf
        b = int(np.argmin(cost))
        # The previous link of the chain wins ties, so the chain ends.
        if len(chain) > 1 and cost[chain[-2]] <= cost[b]:
            b = chain[-2]
        if len(chain) == 1 or b != chain[-2]:
            chain.append(b)
            continue
        del chain[-2:]
        total = mass[a] + mass[b]
        centers[a] = (mass[a] * centers[a] + mass[b] * centers[b]) / total
        mass[a] = total
        alive[b] = False
        # Rounding can put a merge a hair under its children's.
        height = max(np.sqrt(2.0 * cost[b]), made[slot[a]], made[slot[b]])
        made[slot[a]] = height
        pairs.append((slot[a], slot[b]))
        heights.append(height)
        remaining -= 1
    order = np.argsort(heights, kind="stable")
    node = np.arange(n)  # the tree node each row's cluster is now
    children = np.empty((n - 1, 2), dtype=np.int64)
    for j, i in enumerate(order):
        a, b = pairs[i]
        children[j] = sorted((node[a], node[b]))
        node[a] = n + j
    return WardTree(children, np.asarray(heights)[order])


def class_cells(X: np.ndarray, min_rows: int) -> tuple[np.ndarray, CellTree]:
    """Cut the rows of one class that build its structure (half A) into cells of at least min_rows rows.

    A Ward tree (ward_tree) is built on every row of X; each row joins
    its nearest row of X (itself, or an equal row before it), so a node
    holds the rows that join its leaves. From the root, a node of at
    least 2 · min_rows rows is split into its two children. A child of
    fewer than min_rows rows is no cell: the node goes on as its other
    child, and once the cut is done the rows of the small child join the
    cell of their nearest row among the cells under that sibling, so
    they stay in the branch they come from. A child that holds no row
    (copies of a row counted elsewhere, in a pile) is passed over the
    same way. Every node left is a cell: at least min_rows rows, fewer
    than 2 · min_rows but for the rows of the small children it took in
    and for a leaf of the Ward tree holding a pile of equal points.

    Args:
        X: The points of the rows (distinct rows), float64, shape
            (m, d), m >= 2 · min_rows.
        min_rows: The fewest rows of a cell, >= 1.

    Returns:
        The cell of every row of X, 0.. with no gap, numbered in the
        pre-order of the cut; and the cut.
    """
    m = len(X)
    tree = ward_tree(X)
    nearest = nearest_rows(X, X)
    leaves, start, stop = _leaf_ranges(tree.children, m)
    held = np.r_[0, np.cumsum(np.bincount(nearest, minlength=m)[leaves])]
    size = held[stop] - held[start]  # the rows below each node
    sample_cell = np.full(m, -1, dtype=np.int64)
    parent, cell = [], []
    absorbed = []  # (small child, its sibling): rows to pour within the branch
    stack = [(2 * m - 2, -1)]
    while stack:
        v, up = stack.pop()
        while v >= m and size[v] >= 2 * min_rows:
            a, b = tree.children[v - m]
            if size[a] == 0 or size[b] == 0:  # inside a pile: no row to keep
                v = b if size[a] == 0 else a
                continue
            if size[a] < min_rows or size[b] < min_rows:
                small, big = (a, b) if size[a] < min_rows else (b, a)
                absorbed.append((small, big))
                v = big
                continue
            parent.append(up)
            cell.append(-1)
            stack += [(b, len(parent) - 1), (a, len(parent) - 1)]
            v = -1
            break
        if v < 0:
            continue
        parent.append(up)
        cell.append(int(sample_cell.max()) + 1)
        sample_cell[leaves[start[v] : stop[v]]] = cell[-1]
    in_cut = sample_cell >= 0  # the rows of the cells, before any is poured
    for small, big in absorbed:
        rows = leaves[start[small] : stop[small]]
        found = leaves[start[big] : stop[big]]
        found = found[in_cut[found]]
        sample_cell[rows] = sample_cell[found[nearest_rows(X[rows], X[found])]]
    return sample_cell[nearest], CellTree(
        np.asarray(parent, dtype=np.int64), np.asarray(cell, dtype=np.int64)
    )


def merge_nodes(
    tree: CellTree,
    entries: Sequence[Mapping[Hashable, bool | None]],
    counts: Sequence[Mapping[Hashable, tuple[Any, float]]],
    alpha: float,
) -> np.ndarray:
    """Merge the cells of a class into regions up its cut, where no verdict contradicts another.

    Every node of the cut has a verdict on each entry (a defect against
    a target), read on its rows of A: True, False or None (undecided).
    The verdict of an entry whose count is per column
    (single_feature_cut) is that of its column of the most rows. A
    subtree contradicts itself on an entry when a node of it, its top
    included, is True and another False, or, per column, True on two
    columns. A cell is merged. An internal node is merged when its two
    children are, no entry contradicts itself in its subtree, and every
    entry on which one child alone is True has the two children alike:
    their shares do not differ by Fisher's exact test (two-sided,
    p > alpha; per column, on the column of the True child). A True
    child so joins only a sibling as defective as it, and merging never
    dilutes it. An undecided verdict alone never stops a merge. A region
    is a merged node whose parent is not merged (or the root, when
    merged), named by its top node; its verdicts are read afterwards,
    on rows outside A.

    The verdicts and alpha are at the level of the test divided by the
    nodes of the cut (src.report.judge): a surprise sets two children
    apart only when it would stay one among all the nodes, so that a
    class whose share lies near a threshold is not split by chance.

    Args:
        tree: The cut of the class (class_cells).
        entries: Per node of the cut, in its order, the verdict of every
            entry on its rows of A (the raw ones: no defect hides
            another).
        counts: Per node and entry, (x, n) on its rows of A: n the
            rows, x those with the property (an array over the columns
            for an entry per column).
        alpha: The level of the test between siblings, in (0, 0.5).

    Returns:
        The region of every cell, indexed by cell: the index in the cut
        of the top node of its region (so not numbered from 0, nor
        without gaps).
    """
    parent = np.asarray(tree.parent, dtype=np.int64)
    node_cell = np.asarray(tree.cell, dtype=np.int64)
    k = len(parent)
    children: list[list[int]] = [[] for _ in range(k)]
    for v in range(k):
        if parent[v] >= 0:
            children[parent[v]].append(v)
    yes: list[dict[Hashable, set]] = [{} for _ in range(k)]  # columns of a True
    no: list[set] = [set() for _ in range(k)]  # entries with a False
    merged = np.zeros(k, dtype=bool)
    for v in range(k - 1, -1, -1):  # children after their parent
        for entry, value in entries[v].items():
            if value is True:
                yes[v].setdefault(entry, set()).add(_column(counts[v][entry][0]))
            elif value is False:
                no[v].add(entry)
        for c in children[v]:
            for entry, columns in yes[c].items():
                yes[v].setdefault(entry, set()).update(columns)
            no[v] |= no[c]
        if node_cell[v] >= 0:
            merged[v] = True
            continue
        merged[v] = (
            all(merged[c] for c in children[v])
            and not any(len(cols) > 1 or e in no[v] for e, cols in yes[v].items())
            and all(
                _alike(children[v], entry, entries, counts, alpha)
                for entry in entries[v]
            )
        )
    region_of_node = np.full(k, -1, dtype=np.int64)
    for v in range(k):  # a parent before its children
        if merged[v]:
            up = parent[v]
            region_of_node[v] = region_of_node[up] if up >= 0 and merged[up] else v
    leaf = node_cell >= 0
    region = np.empty(int(leaf.sum()), dtype=np.int64)
    region[node_cell[leaf]] = region_of_node[leaf]
    return region


def _column(x: Any) -> int | None:
    """Return the column of the most rows of a count per column, None for a count."""
    return int(np.argmax(x)) if np.ndim(x) else None


def _alike(
    pair: list[int],
    entry: Hashable,
    entries: Sequence[Mapping[Hashable, bool | None]],
    counts: Sequence[Mapping[Hashable, tuple[Any, float]]],
    alpha: float,
) -> bool:
    """Return whether two siblings pass the test of a lone True child on an entry."""
    a, b = pair
    if (entries[a].get(entry) is True) == (entries[b].get(entry) is True):
        return True
    top = a if entries[a].get(entry) is True else b
    (xa, na), (xb, nb) = counts[a][entry], counts[b][entry]
    j = _column(counts[top][entry][0])
    if j is not None:
        xa, xb = xa[j], xb[j]
    xa, xb = int(round(float(xa))), int(round(float(xb)))
    table = [[xa, int(na) - xa], [xb, int(nb) - xb]]
    return fisher_exact(table).pvalue > alpha


def _squared_distances(X: np.ndarray, a: int) -> np.ndarray:
    """Squared euclidean distance of every row of X to row a, exactly symmetric.

    Summed over the differences, not as ||x||² + ||y||² - 2 x·y: the
    distance of row a to row b is then the same float as that of b to a,
    which the nearest-neighbour chain of ward_tree needs to end (with
    rows a hair apart, the rounding of the dot product made a to b
    differ from b to a, and the chain went round three rows forever).

    Args:
        X: The points, shape (n, d), float64.
        a: The row the distances are to, 0 <= a < n.

    Returns:
        The squared distances, shape (n,), 0 at row a.
    """
    diff = X - X[a]
    return np.einsum("ij,ij->i", diff, diff)


def nearest_rows(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Return, for every row of X, the index of its nearest row of Y.

    Euclidean, exact (scikit-learn's brute force), _NEAREST_ROWS rows of
    X at a time; of rows of Y at the same distance, the first.

    Args:
        X: The rows, shape (n, d).
        Y: The rows searched, shape (m, d), m >= 1.

    Returns:
        Shape (n,) int64, in [0, m).
    """
    search = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(Y)
    return np.concatenate(
        [
            search.kneighbors(X[start : start + _NEAREST_ROWS], return_distance=False)[
                :, 0
            ]
            for start in range(0, len(X), _NEAREST_ROWS)
        ]
    ).astype(np.int64)


def _leaf_ranges(
    children: np.ndarray, n: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the leaves in pre-order, and where each node's leaves start and stop."""
    n_nodes = 2 * n - 1
    start, stop = np.zeros(n_nodes, dtype=np.int64), np.zeros(n_nodes, dtype=np.int64)
    leaves = np.empty(n, dtype=np.int64)
    size = np.ones(n_nodes, dtype=np.int64)
    for j, (a, b) in enumerate(children):
        size[n + j] = size[a] + size[b]
    stack = [n_nodes - 1]
    while stack:
        v = stack.pop()
        if v < n:
            leaves[start[v]] = v
            stop[v] = start[v] + 1
            continue
        a, b = children[v - n]
        start[a], start[b] = start[v], start[v] + size[a]
        stop[v] = start[v] + size[v]
        stack += [b, a]
    return leaves, start, stop
