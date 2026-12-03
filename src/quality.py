"""Data-quality defects of the regions of a class, after Flood, Engelen, Aspinall & Desmet.

"Bad Design Smells in Benchmark NIDS Datasets" (EuroS&P 2024). The
cells of `src.cells` are the smallest groups a share is read on; every
node of a class's cut holds the rows of the cells below it, and the
report (src.report) judges every node and merges the cells up the cut
into regions where no verdict changes. Every share is read on the rows
read, a uniform sample of each class (stage cells); every property of
a row read is searched among all the rows of the dataset. The defects
(DEFECTS), in three families:
- STRUCTURAL, facts of single rows, read as shares of a node's rows:
  invalid_values (a null or invalid value, invalid_values),
  duplicates (CSV rows that repeat a row: copies can fall on both
  sides of a train/test split) and label_conflict (a row equal on every
  feature to a row of another class: no classifier tells them apart;
  data.conflict_groups, in stage clean);
- OVERLAP, against a rival class: a row is confused with a class when
  its nearest row in the dataset, itself left out, is of that class and
  nearer than its nearest own row (nearest_rivals, the leave-one-out
  1-NN against every row, exact, no model; a local N3 of Ho & Basu, kDN
  of Smith et al. with one neighbour). A row as near to its nearest
  rival row as to its nearest own row (a tie: they differ from it by the
  same amount) is not confused: no class is nearer. The share of the
  tied rows is logged next to the share confused, as evidence, and read
  by no verdict. minority_overlap: at least one half of the node's rows
  are (rival_shares): its class is the minority where it lies, as rows
  under a wrong label, or a true minority, would be. majority_overlap:
  that share reaches tau, against a class it has no minority_overlap
  against;
- GENERALIZATION: single_feature_cut, against a rival class, at least
  one half of the node's rows are set apart from their nearest rival
  row, of that class, by one column, the same for them all: that column
  carries at least one half of their squared distance to it
  (dominant_columns, shortcut_rows). The verdict says where a model can
  tell the two classes by that column; it does not say that a model
  does, as other columns may tell them too. Next to it, as evidence
  and with no verdict, the part of that distance every column carries
  (distance_parts), summed per cell and rival class: the columns of a
  region ranked by what sets it apart from a rival class;
  low_variability, the node
  lies in a branch of its class's cut that holds at least tau of the
  class's CSV rows and is no more spread than the typical cell, one
  vote per class (branch_spread, low_variability_reference,
  low_variability_verdicts): many rows in the room of a few, near
  copies of one flow.

Every share of a node's rows is read with an interval at a confidence
(share_bounds), and judged against a threshold beyond the error of
sampling (verdict): the node has the defect when the interval lies
past it, has none when it lies short of it, and is undecided otherwise.
The copies of a row are no independent trials: the share of duplicates
is of the CSV rows, its interval on the distinct rows. low_variability
alone is no share: a large branch holds many rows, and its variance is
compared as it is. tau is the one threshold chosen; one half, the
majority, is the other (minority_overlap, single_feature_cut, and the
part of a distance one column carries). Every measure but the copies and the size of a
branch is computed on distinct rows, unweighted.
"""

from __future__ import annotations

__all__ = [
    "DEFECTS",
    "GENERALIZATION",
    "OVERLAP",
    "STRUCTURAL",
    "branch_spread",
    "distance_parts",
    "dominant_columns",
    "invalid_values",
    "low_variability_reference",
    "low_variability_verdicts",
    "nearest_rivals",
    "node_sums",
    "node_verdicts",
    "resolution_rows",
    "rival_shares",
    "share_bounds",
    "shortcut_rows",
    "verdict",
]

import math
from concurrent.futures import ThreadPoolExecutor
from statistics import NormalDist

import numpy as np
import polars as pl

STRUCTURAL = ("invalid_values", "duplicates", "label_conflict")
OVERLAP = ("minority_overlap", "majority_overlap")
GENERALIZATION = ("single_feature_cut", "low_variability")
DEFECTS = STRUCTURAL + OVERLAP + GENERALIZATION


def nearest_rivals(
    points: np.ndarray, labels: np.ndarray, queries: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return, for every row asked, its nearest row of another class, whether it is confused with it or tied, and its nearest own row.

    Euclidean and exact, against every row of the dataset, by brute
    force: the rows are scanned class by class, _REFERENCE_ROWS at a
    time, in double precision (the points are float32, read as float64),
    the rows asked _QUERY_ROWS at a time on _WORKERS threads; the two
    best candidates of each side are kept and their distances computed
    again as sums of squared differences. A row is confused with the
    class of its nearest rival row when that row is nearer than its
    nearest own row, itself left out (the leave-one-out 1-NN on the
    whole dataset); at the same distance (relative tolerance _TIE) it is
    tied and not confused. Of rows at the same distance, the first in
    the scan. The nearest own row is the control of the provenance measures
    (src.provenance).

    Args:
        points: The points of every row, shape (n, d) (a float32
            memmap: only _REFERENCE_ROWS rows are read at once).
        labels: The class code of every row, shape (n,).
        queries: The rows asked, ascending, distinct.

    Returns:
        Per row asked, shape (q,): the position of its nearest row of
        another class (int64, -1 when the rows are of one class);
        whether it is confused with it (float: 1 or 0; 1 for the only
        row of its class, 0 without a rival row); whether it is tied
        (bool: as near to its nearest rival row as to its nearest own
        row; false for the only row of its class and without a rival
        row); and the position of its nearest other row of its class
        (int64, -1 for the only row of its class).
    """
    labels = np.asarray(labels)
    queries = np.asarray(queries, dtype=np.int64)
    q = len(queries)
    Q = np.asarray(points[queries], dtype=np.float64)
    mine = labels[queries]
    best = {side: _Candidates(q) for side in ("own", "rival")}
    blocks = [slice(b, min(b + _QUERY_ROWS, q)) for b in range(0, q, _QUERY_ROWS)]
    with ThreadPoolExecutor(_WORKERS) as pool:
        for k in np.unique(labels):
            of_k = np.flatnonzero(labels == k)
            asked_k = mine == k
            for start in range(0, len(of_k), _REFERENCE_ROWS):
                ref = of_k[start : start + _REFERENCE_ROWS]
                R = np.asarray(points[ref], dtype=np.float64)
                minus_two, norm = -2.0 * R.T, np.einsum("ij,ij->i", R, R)

                def nearest(block: slice) -> tuple[slice, np.ndarray, np.ndarray]:
                    G = Q[block] @ minus_two  # squared distance minus |q|²
                    G += norm
                    _leave_out(G, queries[block], asked_k[block], ref)
                    at = G.argmin(axis=1)
                    return block, G[np.arange(len(at)), at], at

                for block, value, at in pool.map(nearest, blocks):
                    own = asked_k[block]
                    rows = np.arange(block.start, block.stop)
                    best["own"].add(rows[own], value[own], ref[at[own]])
                    best["rival"].add(rows[~own], value[~own], ref[at[~own]])
    mine_d, own_row = best["own"].exact(points, Q)
    rival_d, rival_row = best["rival"].exact(points, Q)
    has_rival = rival_row >= 0
    with np.errstate(invalid="ignore"):  # inf - inf where a side has no row
        tie = np.abs(rival_d - mine_d) <= _TIE * np.maximum(mine_d, 1.0)
    tie &= has_rival & (own_row >= 0)
    confused = ((rival_d < mine_d) & ~tie).astype(np.float64)
    confused[own_row < 0] = 1.0  # no row of its own: its nearest row is a rival's
    confused[~has_rival] = 0.0
    return rival_row, confused, tie, own_row


def rival_shares(
    cell: np.ndarray,
    rows: np.ndarray,
    rival_row: np.ndarray,
    confused: np.ndarray,
    tied: np.ndarray,
    cell_class: np.ndarray,
) -> list[tuple[int, int, list[int], float, float]]:
    """Return, per cell and rival class, its rival cells and the shares of its rows read confused and tied with that class.

    The rival classes of a cell are the classes of the nearest rival
    rows of its rows read, its rival cells of a class the cells those
    rows lie in. The shares are over the cell's rows read: of the rows
    whose nearest rival row is of that class, those confused with it,
    and those tied (as near to it as to their nearest own row).

    Args:
        cell: The cell of every row of the dataset, shape (n,).
        rows: The rows read (nearest_rivals' queries), shape (q,).
        rival_row: Their nearest rows of another class (nearest_rivals),
            shape (q,), -1 for none.
        confused: Whether each is confused with it (1 or 0), shape (q,).
        tied: Whether each is tied with it, shape (q,).
        cell_class: The class of every cell.

    Returns:
        (cell, rival class, its rival cells of that class sorted, the
        share confused, the share tied), sorted by cell then class; none
        for rows without a rival row.
    """
    cell, rival_row = np.asarray(cell), np.asarray(rival_row)
    own_cell = cell[np.asarray(rows, dtype=np.int64)]
    confused, cell_class = np.asarray(confused, dtype=np.float64), np.asarray(
        cell_class
    )
    tied = np.asarray(tied, dtype=bool)
    size = np.bincount(own_cell, minlength=len(cell_class))
    found: dict[tuple[int, int], list] = {}
    for i in np.flatnonzero(rival_row >= 0).tolist():
        other = int(cell[rival_row[i]])
        entry = found.setdefault(
            (int(own_cell[i]), int(cell_class[other])), [set(), 0.0, 0.0]
        )
        entry[0].add(other)
        entry[1] += float(confused[i])
        entry[2] += float(tied[i])
    return [
        (c, k, sorted(cells), total / size[c], ties / size[c])
        for (c, k), (cells, total, ties) in sorted(found.items())
    ]


class _Candidates:
    """The two best rows found so far for every row asked, on one side (own or rival)."""

    def __init__(self, q: int) -> None:
        self.value = np.full((q, 2), np.inf)
        self.row = np.full((q, 2), -1, dtype=np.int64)

    def add(self, asked: np.ndarray, value: np.ndarray, row: np.ndarray) -> None:
        """Offer one row to each row asked; a tie keeps the row found first."""
        first = value < self.value[asked, 0]
        second = ~first & (value < self.value[asked, 1])
        a = asked[first]
        self.value[a, 1], self.row[a, 1] = self.value[a, 0], self.row[a, 0]
        self.value[a, 0], self.row[a, 0] = value[first], row[first]
        b = asked[second]
        self.value[b, 1], self.row[b, 1] = value[second], row[second]

    def exact(self, points: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the exact distance and the row of the nearer candidate (the first on a tie), inf and -1 for none."""
        distance = np.full(self.row.shape, np.inf)
        for c in range(2):
            has = np.flatnonzero(self.row[:, c] >= 0)
            found = np.asarray(points[self.row[has, c]], dtype=np.float64)
            diff = Q[has] - found
            distance[has, c] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
        pick = (distance[:, 1] < distance[:, 0]).astype(np.int64)
        at = np.arange(len(pick))
        return distance[at, pick], np.where(
            np.isfinite(distance[at, pick]), self.row[at, pick], -1
        )


def _leave_out(
    G: np.ndarray, asked: np.ndarray, own: np.ndarray, ref: np.ndarray
) -> None:
    """Set to inf the entry of every row asked against itself, when it is among the rows ref (ascending)."""
    rows = np.flatnonzero(own)
    if not len(rows):
        return
    at = np.searchsorted(ref, asked[rows])
    inside = at < len(ref)
    rows, at = rows[inside], at[inside]
    hit = ref[at] == asked[rows]
    G[rows[hit], at[hit]] = np.inf


def invalid_values(features: pl.DataFrame, unparsable: pl.DataFrame) -> pl.DataFrame:
    """List every null or invalid cell, with its kind.

    Kinds (data.KINDS): "unparsable" for a cell of unparsable (a
    numeric cell whose text was not a number, null in features),
    "empty" for any other null, "nan" and "inf" (either sign) for a
    float that is not finite.

    Args:
        features: The columns of the data file but DUPLICATES and
            LABEL, one row per row.
        unparsable: The cells whose text was not a number (paths.
            read_unparsable): columns row and column.

    Returns:
        Columns row (Int64), column (String), kind (String), one row
        per null or invalid cell, sorted by row then column order.
    """
    order = {column: i for i, column in enumerate(features.columns)}
    bad = {(row, column) for row, column in unparsable.iter_rows()}
    cells = []
    for column in features.columns:
        values = features[column]
        empty = values.is_null().to_numpy()
        for row in np.flatnonzero(empty).tolist():
            kind = "unparsable" if (row, column) in bad else "empty"
            cells.append((row, column, kind))
        if values.dtype.is_float():
            x = values.to_numpy()
            for row in np.flatnonzero(np.isnan(x) & ~empty).tolist():
                cells.append((row, column, "nan"))
            for row in np.flatnonzero(np.isinf(x)).tolist():
                cells.append((row, column, "inf"))
    cells.sort(key=lambda cell: (cell[0], order[cell[1]]))
    return pl.DataFrame(
        cells,
        schema={"row": pl.Int64, "column": pl.String, "kind": pl.String},
        orient="row",
    )


def share_bounds(share: float, n: float, confidence: float) -> tuple[float, float]:
    """Return the interval of a share of rows: Wilson's score interval.

    Each bound is one-sided at confidence: the share is under the upper
    bound, or over the lower, with that probability.

    Args:
        share: The share observed, in [0, 1].
        n: The rows it is a share of; (0, 1) when none.
        confidence: The level, in (0.5, 1).

    Returns:
        The lower and the upper bound, in [0, 1].
    """
    if n <= 0:
        return 0.0, 1.0
    z = NormalDist().inv_cdf(confidence)
    z2 = z * z
    centre = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = z * math.sqrt(share * (1 - share) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # it holds the share, but for rounding at 0 and 1
    return min(max(0.0, centre - half), share), max(min(1.0, centre + half), share)


def resolution_rows(tau: float, confidence: float) -> int:
    """Return the fewest rows on which a share tau away from a threshold of the report is decided.

    The report reads a share of a cell's rows against two thresholds,
    tau and one half. On n rows, a share at a threshold t plus tau must
    have its lower bound (share_bounds) at t or over, and one at t
    minus tau its upper bound under t: a cell of n rows is then
    undecided only within tau of a threshold. With the normal interval
    that is n >= z² s (1 - s) / tau² for a share s, with z the quantile
    of confidence, at most z² / (4 tau²) near one half (68 rows at tau
    0.1 and 0.95, 31 at tau 0.15); this returns the first such n on
    the interval the method uses. Against tau alone, a share of 0 is
    decided from z² (1 - tau) / tau rows on, far fewer: one half is
    where a share is the least certain.

    Args:
        tau: The threshold, in (0, 0.5].
        confidence: The level of the interval, in (0.5, 1).

    Returns:
        The rows, >= 1.
    """

    def decided(n: int) -> bool:
        return all(
            share_bounds(t + tau, n, confidence)[0] >= t
            and share_bounds(t - tau, n, confidence)[1] < t
            for t in (tau, 0.5)
        )

    n = 1
    while not decided(n):
        n += 1
    return n


def verdict(low: float, high: float, threshold: float) -> bool | None:
    """Return whether a measure reaches a threshold beyond the error of sampling.

    Args:
        low: The lower bound of the measure.
        high: The upper bound.
        threshold: The threshold.

    Returns:
        True when low >= threshold, False when high < threshold, None
        (undecided) otherwise.
    """
    if low >= threshold:
        return True
    if high < threshold:
        return False
    return None


def branch_spread(
    points: np.ndarray, cell: np.ndarray, parent: np.ndarray, node_cell: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return how far the rows of every branch of a tree lie from their centre.

    Exact, from the sums of every cell (its rows, their sum, the sum of
    their squared norms), added up the tree: the variance of a branch
    is the mean squared distance of its rows to its centroid.

    Args:
        points: The rows, shape (n, d) (distinct, unweighted).
        cell: The cell of every row.
        parent: The parent of every node, -1 for a root; a parent comes
            before its children.
        node_cell: The cell of every node, -1 for a node that is not a
            cell; the cells are the leaves.

    Returns:
        Per node, shape (k,): the variance of its rows, and its rows.
    """
    points = np.asarray(points, dtype=np.float64)
    parent, node_cell = np.asarray(parent), np.asarray(node_cell)
    centre = points.mean(axis=0)  # sums about it: no cancellation far away
    order = np.argsort(np.asarray(cell), kind="stable")
    ids, starts = np.unique(np.asarray(cell)[order], return_index=True)
    rows_of = dict(zip(ids.tolist(), np.split(order, starts[1:])))
    k = len(parent)
    variance, n_rows = np.zeros(k), np.zeros(k, dtype=np.int64)
    pending: dict[int, list] = {}  # the sums of the children seen of a node
    for v in range(k - 1, -1, -1):  # children after their parent
        if node_cell[v] >= 0:
            Z = points[rows_of.get(int(node_cell[v]), np.empty(0, int))] - centre
            sums = [len(Z), Z.sum(0), float(np.einsum("ij,ij->", Z, Z))]
        else:
            sums = pending.pop(v)
        n, s1, s2 = sums
        if n:
            c = s1 / n
            variance[v] = max(s2 / n - c @ c, 0.0)
            n_rows[v] = n
        if parent[v] >= 0:
            if parent[v] in pending:
                pending[parent[v]] = [a + b for a, b in zip(pending[parent[v]], sums)]
            else:
                pending[parent[v]] = list(sums)
    return variance, n_rows


def distance_parts(X: np.ndarray, R: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Return, per row, the part of its squared distance to its nearest rival row that every column carries.

    The squared euclidean distance between a row and its nearest rival
    row (nearest_rivals) is the sum, over the original columns, of the
    squared differences on their point columns (a numeric column one, a
    categorical its one-hot slots). The part of a column is its share of
    that sum: the parts of a row add up to 1.

    Args:
        X: The points of the rows, shape (q, d) float64.
        R: The points of their nearest rival rows, shape (q, d) float64.
        owner: The original column of every point column, shape (d,),
            0 to c - 1.

    Returns:
        Shape (q, c) float64, in [0, 1]: per row the part of every
        original column, a row of zeros for a row equal to its rival row
        (a label conflict: no distance).
    """
    part = _column_distances(X, R, owner)
    total = part.sum(axis=1, keepdims=True)
    return np.divide(part, total, out=np.zeros_like(part), where=total > 0)


def dominant_columns(X: np.ndarray, R: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Return, per row, the column that carries at least half of its squared distance to its nearest rival row.

    The squared euclidean distance between a row and its nearest rival
    row (nearest_rivals) is the sum, over the original columns, of the
    squared differences on their point columns (a numeric column one, a
    categorical its one-hot slots). A column carries the distance when
    its part is one half or more: the two rows lie close on every other
    column taken together, and that column alone sets them apart, so a
    model can tell them by it and by nothing else near them. One half,
    the majority, is the threshold of minority_overlap: no other is
    chosen. A row equal to its rival row (a label conflict) has no
    distance and no column.

    Args:
        X: The points of the rows, shape (q, d) float64.
        R: The points of their nearest rival rows, shape (q, d) float64.
        owner: The original column of every point column, shape (d,),
            0 to c - 1.

    Returns:
        Per row, shape (q,) int64: the column that carries at least half
        of the distance (ties to the lower column), -1 for none (no
        column does, or the distance is 0).
    """
    part = _column_distances(X, R, owner)
    total = part.sum(axis=1)
    top = part.argmax(axis=1) if part.shape[1] else np.zeros(len(part), dtype=np.int64)
    carried = (total > 0) & (2 * part[np.arange(len(part)), top] >= total)
    return np.where(carried, top, -1).astype(np.int64)


def _column_distances(X: np.ndarray, R: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Return, per row and original column, the squared distance between the row and its rival row on that column.

    Args:
        X: The points of the rows, shape (q, d).
        R: The points of their nearest rival rows, shape (q, d).
        owner: The original column of every point column, shape (d,),
            0 to c - 1.

    Returns:
        Shape (q, c) float64: the squared differences on the point
        columns of every original column, summed.
    """
    X, R = np.asarray(X, dtype=np.float64), np.asarray(R, dtype=np.float64)
    owner = np.asarray(owner, dtype=np.int64)
    width = int(owner.max()) + 1 if len(owner) else 0
    to_column = np.zeros((len(owner), width))
    to_column[np.arange(len(owner)), owner] = 1.0
    return ((X - R) ** 2) @ to_column


def shortcut_rows(
    cell: np.ndarray,
    rows: np.ndarray,
    rival_row: np.ndarray,
    column: np.ndarray,
    parts: np.ndarray,
    labels: np.ndarray,
) -> list[tuple[int, int, int, int, float]]:
    """Return, per cell, rival class and column, its rows read that column sets apart and the distance it carries.

    Args:
        cell: The cell of every row of the dataset, shape (n,).
        rows: The rows read (nearest_rivals' queries), shape (q,).
        rival_row: Their nearest rows of another class, shape (q,), -1
            for none.
        column: The column that carries the distance of each to it
            (dominant_columns), shape (q,), -1 for none.
        parts: The part of that distance every column carries
            (distance_parts), shape (q, c), zeros for a row without a
            rival row.
        labels: The class code of every row of the dataset, shape (n,).

    Returns:
        (cell, rival class, column, rows, distance), sorted: of the
        cell's rows read whose nearest rival row is of the rival class,
        those whose distance to it the column carries (at least half),
        and the sum of the parts of their distances the column carries
        (in rows: the parts of a row add up to 1). One entry per column
        with a part above 0; none for a row without a rival row or
        equal to it.
    """
    rows = np.asarray(rows, dtype=np.int64)
    rival_row, column = np.asarray(rival_row), np.asarray(column)
    parts = np.asarray(parts, dtype=np.float64)
    has = rival_row >= 0
    if not has.any():
        return []
    keys = np.stack(
        [np.asarray(cell)[rows[has]], np.asarray(labels)[rival_row[has]]], axis=1
    )
    groups, at = np.unique(keys, axis=0, return_inverse=True)
    at = at.ravel()
    distance = np.zeros((len(groups), parts.shape[1]))
    np.add.at(distance, at, parts[has])
    counted = np.zeros_like(distance)
    carried = column[has] >= 0
    np.add.at(counted, (at[carried], column[has][carried]), 1.0)
    return [
        (
            int(groups[g, 0]),
            int(groups[g, 1]),
            int(j),
            int(counted[g, j]),
            float(distance[g, j]),
        )
        for g, j in zip(*np.nonzero(distance > 0))
    ]


def node_sums(
    parent: np.ndarray, node_cell: np.ndarray, per_cell: np.ndarray
) -> np.ndarray:
    """Return, per node of a cut, the sum of a measure of the cells below it.

    Args:
        parent: The parent of every node, -1 for a root; a parent comes
            before its children.
        node_cell: The cell of every node, -1 for a node that is not a
            cell; the cells are the leaves.
        per_cell: The measure of every cell, indexed by cell, shape
            (m,) or (m, c).

    Returns:
        Per node, shape (k,) or (k, c): the sum over its cells, in the
        dtype of per_cell.
    """
    parent, node_cell = np.asarray(parent), np.asarray(node_cell)
    per_cell = np.asarray(per_cell)
    out = np.zeros((len(parent),) + per_cell.shape[1:], dtype=per_cell.dtype)
    leaf = node_cell >= 0
    out[leaf] = per_cell[node_cell[leaf]]
    for v in range(len(parent) - 1, -1, -1):  # children after their parent
        if parent[v] >= 0:
            out[parent[v]] += out[v]
    return out


def low_variability_reference(
    variance: np.ndarray, node_cell: np.ndarray, node_class: np.ndarray
) -> float:
    """Return the reference of low_variability: the variance of the typical cell, one vote per class.

    Per class, the variance of its median cell; the reference is the
    median of these over the classes. Every cell holds about as many
    distinct rows (one to two times min_rows), so its variance is the
    room a typical group of neighbouring rows of that size takes. One
    vote per class keeps a class from weighing by its number of cells,
    which its size and its sample set (the cells of a class read on a
    sample are wider): the classes read whole keep their verdicts
    whatever the sample of the others. It depends on tau, which sets the
    size of the cells.

    Args:
        variance: The variance of every node of the cuts of every class
            (branch_spread).
        node_cell: The cell of every node, -1 for a node that is not a
            cell.
        node_class: The class code of every node.

    Returns:
        The median over the classes of the variance of their median
        cell, >= 0.
    """
    variance, node_cell = np.asarray(variance), np.asarray(node_cell)
    node_class = np.asarray(node_class)
    leaf = node_cell >= 0
    per_class = [
        np.median(variance[leaf & (node_class == c)])
        for c in np.unique(node_class[leaf])
    ]
    return float(np.median(per_class))


def low_variability_verdicts(
    parent: np.ndarray,
    n_read: np.ndarray,
    variance: np.ndarray,
    reference: float,
    tau: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return, per node of the cuts, whether it lies in a large compact branch of its class.

    A branch is large when it holds at least tau of the CSV rows of its
    root (its class), and compact when its variance is at most the
    reference (low_variability_reference): many rows in the room of a
    typical cell, near copies of one flow. A node has low_variability
    when it or a node above it is large and compact. No interval: a
    large branch holds many rows, and its variance is stable.

    Args:
        parent: The parent of every node, -1 for a root; a parent comes
            before its children.
        n_read: The CSV rows below every node.
        variance: The variance of every node's distinct rows
            (branch_spread).
        reference: The variance of the typical cell
            (low_variability_reference).
        tau: The share of its class a branch must hold, in (0, 0.5].

    Returns:
        Per node, shape (k,): whether it has low_variability (bool), and
        the highest large compact node on its path from the root (int64,
        -1 for none).
    """
    parent = np.asarray(parent)
    n_read, variance = np.asarray(n_read, dtype=np.float64), np.asarray(variance)
    k = len(parent)
    root = np.arange(k)
    top = np.full(k, -1, dtype=np.int64)  # the highest large compact node on the path
    for v in range(k):  # a parent before its children
        up = parent[v]
        if up >= 0:
            root[v], top[v] = root[up], top[up]
        large = n_read[v] >= tau * n_read[root[v]]
        if top[v] < 0 and large and variance[v] <= reference:
            top[v] = v
    return top >= 0, top


def node_verdicts(
    own: int,
    n_classes: int,
    n_rows: float,
    n_read: float,
    missing_rows: float,
    conflict_rows: float,
    confused: dict[int, float],
    shortcut: dict[int, float],
    low_variability: bool,
    tau: float,
    confidence: float,
) -> dict[tuple[str, int | None], bool | None]:
    """Return the verdict of every entry of a node: a defect against a target.

    Every share is read with its interval (share_bounds) on the node's
    distinct rows, against its threshold (verdict):
    - invalid_values and label_conflict: the share of its distinct rows
      with a null or invalid value, or equal to a row of another class,
      against tau;
    - duplicates: the share of its CSV rows that repeat a row, against
      tau, its interval on the distinct rows (the copies of a row are no
      independent trials: the rows are the clusters);
    - against every other class k: the share of its rows confused with
      k (0 when none is), minority_overlap against one half,
      majority_overlap against tau;
    - single_feature_cut, against every other class k: the most of its
      rows, over the columns, whose distance to their nearest rival row,
      of class k, one column carries (shortcut), against one half: most
      of its rows are set apart from the rows of k next to them by that
      column;
    - low_variability, against no class: as low_variability_verdicts
      found it, never undecided.

    Args:
        own: The class code of the node.
        n_classes: The number of classes.
        n_rows: Its distinct rows, > 0.
        n_read: Its CSV rows.
        missing_rows: Its distinct rows with a null or invalid value.
        conflict_rows: Its distinct rows equal to a row of another
            class.
        confused: By rival class, its rows confused with it (nearer to
            a row of it than to any row of its own; a tie is not).
        shortcut: By rival class, the most of its distinct rows, over the
            columns, whose distance to their nearest rival row, of that
            class, one column carries (dominant_columns).
        low_variability: Whether it has low_variability.
        tau: The threshold, in (0, 0.5].
        confidence: The level of the intervals, in (0.5, 1).

    Returns:
        By (defect, class code or None), True, False or None
        (undecided).
    """

    def judged(share: float, n: float, threshold: float) -> bool | None:
        return verdict(*share_bounds(share, n, confidence), threshold)

    copies = (n_read - n_rows) / n_read if n_read > 0 else 0.0
    found: dict[tuple[str, int | None], bool | None] = {
        ("invalid_values", None): judged(missing_rows / n_rows, n_rows, tau),
        ("duplicates", None): judged(copies, n_rows, tau),
        ("label_conflict", None): judged(conflict_rows / n_rows, n_rows, tau),
    }
    for k in range(n_classes):
        if k == own:
            continue
        bounds = share_bounds(confused.get(k, 0.0) / n_rows, n_rows, confidence)
        found[("minority_overlap", k)] = verdict(*bounds, 0.5)
        found[("majority_overlap", k)] = verdict(*bounds, tau)
        found[("single_feature_cut", k)] = judged(
            shortcut.get(k, 0.0) / n_rows, n_rows, 0.5
        )
    found[("low_variability", None)] = bool(low_variability)
    return found


_TIE = 1e-9  # relative tolerance under which two distances tie
_REFERENCE_ROWS = 16_384  # rows of the dataset nearest_rivals reads at once
_QUERY_ROWS = 2_048  # rows asked nearest_rivals compares at once, on each thread
_WORKERS = 4  # threads of nearest_rivals
