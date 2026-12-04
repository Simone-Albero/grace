"""Data-quality defects of the regions of a class, after Flood, Engelen, Aspinall & Desmet.

"Bad Design Smells in Benchmark NIDS Datasets" (EuroS&P 2024). The
cells of `src.cells` are the smallest groups a share is read on; every
node of a class's cut holds the rows of the cells below it, and the
report (src.report) merges the cells up the cut into regions and judges
them. The rows read of a class, a uniform sample of it, are split in two
halves (graph.sample_halves): the rows of half A choose the regions, and
never judge them. Every property of a row is searched among all the rows
of the dataset. Each defect (DEFECTS) is a share of a region's distinct
rows with a property, in three families:
- STRUCTURAL, facts of single rows: invalid_values (a null or invalid
  value, invalid_values), duplicates (a row with a copy in the CSV:
  copies can fall on both sides of a train/test split) and
  label_conflict (a row equal on every feature to a row of another
  class: no classifier tells them apart; data.conflict_groups, in stage
  clean);
- OVERLAP, against a rival class k: a row is confused with k when its
  nearest row of k is nearer than its nearest own row, itself left out
  (nearest_rivals, confusion: the leave-one-out 1-NN against every row,
  class by class, exact, no model; a local N3 of Ho & Basu, kDN of Smith
  et al. with one neighbour). A row as near to both (a tie: they differ
  from it by the same amount) is not confused: no class is nearer.
  minority_overlap: at least one half of the region's rows are confused
  with k: its class is the minority where it lies, as rows under a wrong
  label, or a true minority, would be. majority_overlap: that share
  reaches tau, against a class it has no minority_overlap against;
- GENERALIZATION: single_feature_cut, against a rival class k, at least
  one half of the region's rows are set apart from their nearest row of
  k by one column, the same for them all: that column carries at least
  one half of their squared distance to it (dominant_columns,
  shortcut_rows). The verdict says where a model can tell the two
  classes by that column; it does not say that a model does, as other
  columns may tell them too. Next to it, as evidence and with no
  verdict, the part of that distance every column carries
  (distance_parts): the columns of a region ranked by what sets it apart
  from k. low_variability, the region has little variety within: at
  least tau of its distinct rows have a near copy in their class, a row
  equal to them once numbers are rounded to a few significant digits
  (near_copies). The variety is measured at the precision of the data,
  not against other cells: the cells are filled by count, so how wide
  one is says how crowded its class is there, not that it has a defect.

The properties of OVERLAP and single_feature_cut (SEARCHED) are known
for the rows read only, whose nearest rows are searched: a region judges
them on its rows of half B. The others are known for every row: a region
judges them on all its rows outside A. A class with too few rows read to
be cut is one region, judged on all its rows.

Every share is tested against its threshold by two one-sided exact
binomial tests (share_test). The share is a propensity, the probability
that a row of the class falling there has the property: the rows of a
class are exchangeable draws, the rows of the other classes are fixed
(confusion is measured against them). A verdict is yes (the share
reaches the threshold), no (it is under it) or undecided (verdict); over
the dataset the p-values are corrected by Benjamini and Hochberg
(false_discovery). tau is the one threshold chosen; one half, the
majority, is the other (minority_overlap, single_feature_cut, and the
part of a distance one column carries). A cell holds at least min_rows
rows of A, the fewest on which a test reaches the power asked at a share
tau past a threshold (min_rows). Every measure is of distinct rows,
unweighted: the copies of a row count only in duplicates, as a fact of
the row.
"""

from __future__ import annotations

__all__ = [
    "DEFECTS",
    "GENERALIZATION",
    "OVERLAP",
    "SEARCHED",
    "STRUCTURAL",
    "Counts",
    "confusion",
    "distance_parts",
    "dominant_columns",
    "entries",
    "entry_counts",
    "entry_test",
    "false_discovery",
    "invalid_values",
    "min_rows",
    "min_rows_cases",
    "near_copies",
    "nearest_rivals",
    "node_sums",
    "node_verdicts",
    "rival_counts",
    "share_interval",
    "share_test",
    "shortcut_rows",
    "verdict",
]

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.stats import beta, binom, false_discovery_control

from src.data import group_copies

STRUCTURAL = ("invalid_values", "duplicates", "label_conflict")
OVERLAP = ("minority_overlap", "majority_overlap")
GENERALIZATION = ("single_feature_cut", "low_variability")
DEFECTS = STRUCTURAL + OVERLAP + GENERALIZATION
SEARCHED = OVERLAP + ("single_feature_cut",)
# the defects whose property is known for the rows read only (their nearest rows
# are searched): judged on the rows of half B; the others on all the rows outside A


@dataclass(frozen=True)
class Counts:
    """What the entries of g groups of rows (cells, nodes or regions) count, on one set of their rows.

    The set is half A, the rows that choose the regions, or the rows
    that judge them, outside A. Every count is of distinct rows.

    Attributes:
        rows: The rows of the set, shape (g,): the rows of the entries
            whose property every row has (all the rows outside A, when
            the set judges).
        read: Those of them read, shape (g,): the rows of the SEARCHED
            entries (the rows of B, when the set judges; rows on A).
        missing: Of rows, those with a null or invalid value, shape (g,).
        copied: Of rows, those with a copy in the CSV, shape (g,).
        conflict: Of rows, those equal on every feature to a row of
            another class, shape (g,).
        near: Of rows, those with a near copy in their class
            (near_copies), shape (g,).
        confused: Of read, per class, those confused with it
            (confusion), shape (g, classes); 0 against their own class.
        shortcut: Of read, per class and original column, those whose
            squared distance to their nearest row of that class the
            column carries (dominant_columns), shape (g, classes,
            columns); 0 against their own class.
    """

    rows: np.ndarray
    read: np.ndarray
    missing: np.ndarray
    copied: np.ndarray
    conflict: np.ndarray
    near: np.ndarray
    confused: np.ndarray
    shortcut: np.ndarray


def nearest_rivals(
    points: np.ndarray, labels: np.ndarray, queries: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return, for every row asked, its nearest row of every class and the distance to it.

    Euclidean and exact, against every row of the dataset, by brute
    force: the rows are scanned class by class, _REFERENCE_ROWS at a
    time, in double precision (the points are float32, read as float64),
    the rows asked _QUERY_ROWS at a time on _WORKERS threads; per class
    the two best candidates are kept and their distances computed again
    as sums of squared differences. Against its own class a row asked
    leaves itself out (the leave-one-out 1-NN), so its nearest own row
    is another row. Of rows of a class at the same distance, the first
    in the scan.

    Args:
        points: The points of every row, shape (n, d) (a float32
            memmap: only _REFERENCE_ROWS rows are read at once).
        labels: The class code of every row, shape (n,), in
            [0, n_classes).
        queries: The rows asked, ascending, distinct.
        n_classes: The number of classes.

    Returns:
        Per row asked and class, shape (q, n_classes): the position of
        its nearest row of that class (int64, -1 for a class with no
        row, and against its own class for the only row of it) and the
        distance to it (float64, inf where there is no row).
    """
    labels = np.asarray(labels)
    queries = np.asarray(queries, dtype=np.int64)
    q = len(queries)
    Q = np.asarray(points[queries], dtype=np.float64)
    mine = labels[queries]
    row = np.full((q, n_classes), -1, dtype=np.int64)
    distance = np.full((q, n_classes), np.inf)
    blocks = [slice(b, min(b + _QUERY_ROWS, q)) for b in range(0, q, _QUERY_ROWS)]
    with ThreadPoolExecutor(_WORKERS) as pool:
        for k in range(n_classes):
            of_k = np.flatnonzero(labels == k)
            if not len(of_k):
                continue
            asked_k = mine == k
            best = _Candidates(q)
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
                    best.add(np.arange(block.start, block.stop), value, ref[at])
            distance[:, k], row[:, k] = best.exact(points, Q)
    return row, distance


def confusion(distance: np.ndarray, own: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return, per row and class, whether the row is confused with the class, or tied with it.

    A row is confused with a class k other than its own when its nearest
    row of k is nearer than its nearest own row; at the same distance
    (relative tolerance _TIE, where both are finite) it is tied and not
    confused: no class is nearer. The only row of its class (no own row,
    an infinite distance) is confused with every class that has a row.

    Args:
        distance: Per row and class, the distance to its nearest row of
            the class (nearest_rivals), shape (q, classes), inf for none.
        own: The class code of every row, shape (q,).

    Returns:
        confused and tied, bool, shape (q, classes); both False against
        the row's own class and against a class with no row.
    """
    distance = np.asarray(distance, dtype=np.float64)
    own = np.asarray(own, dtype=np.int64)
    at = np.arange(len(own))
    mine = distance[at, own][:, None]
    has = np.isfinite(distance)
    with np.errstate(invalid="ignore"):  # inf - inf where neither has a row
        tied = has & np.isfinite(mine)
        tied &= np.abs(distance - mine) <= _TIE * np.maximum(mine, 1.0)
    confused = has & (distance < mine) & ~tied
    confused[at, own] = tied[at, own] = False
    return confused, tied


def rival_counts(
    cell: np.ndarray,
    rows: np.ndarray,
    built: np.ndarray,
    nearest: np.ndarray,
    confused: np.ndarray,
    tied: np.ndarray,
) -> list[tuple[int, int, list[int], int, int, int, int]]:
    """Return, per cell and rival class, its rival cells and its rows read confused and tied with that class, per half.

    The rival cells of a cell, of a class, are the cells of the nearest
    rows of that class of its rows confused with it. The rows of A are
    the rows read that build the structure (built), the rows of B the
    other rows read.

    Args:
        cell: The cell of every row of the dataset, shape (n,).
        rows: The rows read (nearest_rivals' queries), shape (q,).
        built: Whether each is in half A, shape (q,), bool.
        nearest: Their nearest row of every class (nearest_rivals),
            shape (q, classes), -1 for none.
        confused: Whether each is confused with every class
            (confusion), shape (q, classes), bool.
        tied: Whether each is tied with every class, shape (q, classes),
            bool.

    Returns:
        (cell, rival class, its rival cells of that class sorted, rows
        of A confused, rows of A tied, rows of B confused, rows of B
        tied), sorted by cell then class; one entry per cell and class
        with a row confused or tied, none for the others.
    """
    cell = np.asarray(cell)
    rows = np.asarray(rows, dtype=np.int64)
    built = np.asarray(built, dtype=bool)
    nearest = np.asarray(nearest)
    confused, tied = np.asarray(confused, dtype=bool), np.asarray(tied, dtype=bool)
    own_cell = cell[rows]
    m = int(cell.max()) + 1 if len(cell) else 0
    found: dict[tuple[int, int], tuple] = {}
    for k in range(confused.shape[1]):
        conf, tie = confused[:, k], tied[:, k]
        if not (conf.any() or tie.any()):
            continue
        halves = (conf & built, tie & built, conf & ~built, tie & ~built)
        counts = [np.bincount(own_cell[half], minlength=m) for half in halves]
        others: dict[int, list[int]] = {}
        if conf.any():
            pairs = np.stack([own_cell[conf], cell[nearest[conf, k]]], axis=1)
            for c, other in np.unique(pairs, axis=0).tolist():
                others.setdefault(c, []).append(other)
        for c in np.flatnonzero(sum(counts) > 0).tolist():
            found[(c, k)] = (others.get(c, []), *(int(x[c]) for x in counts))
    return [(c, k, *found[(c, k)]) for c, k in sorted(found)]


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


def share_test(x: Any, n: Any, target: float) -> tuple[np.ndarray, np.ndarray]:
    """Return the p-values of the two one-sided exact binomial tests of a share against a target.

    x of n rows have a property; the share is the probability that a
    row has it (the rows are exchangeable draws of their class). p_yes
    is the p-value of "the share reaches target" (a small p_yes decides
    it), P(X >= x) at a share of target; p_no that of "the share is
    under target", P(X <= x). A count that is no whole number (a sum of
    floats a hair off) is rounded down for p_yes and up for p_no: the
    test then never claims more than a whole count would.

    Args:
        x: The rows with the property, >= 0, scalar or array.
        n: The rows, >= x, scalar or array of the same shape.
        target: The threshold, in (0, 1).

    Returns:
        p_yes and p_no, in [0, 1], of the shape of x; (1, 1) where
        n = 0.
    """
    x, n = np.asarray(x, dtype=np.float64), np.asarray(n, dtype=np.float64)
    down, up = np.floor(x + _ROUNDING), np.ceil(x - _ROUNDING)
    empty = n <= 0
    p_yes = np.where(empty, 1.0, binom.sf(down - 1, n, target))
    p_no = np.where(empty, 1.0, binom.cdf(up, n, target))
    return p_yes[()], p_no[()]


def share_interval(
    x: Any, n: Any, confidence: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a share, x / n, with its one-sided Clopper–Pearson bounds.

    Each bound holds at confidence on its own: the share lies over low,
    or under high, with that probability. They are the bounds of
    share_test, so a verdict and its bounds never disagree: p_yes <=
    1 - confidence exactly when low >= the target, and p_no <=
    1 - confidence exactly when high <= the target. A count that is no
    whole number is rounded as in share_test.

    Args:
        x: The rows with the property, >= 0, scalar or array.
        n: The rows, >= x, scalar or array of the same shape.
        confidence: The level, in (0.5, 1).

    Returns:
        The share, low and high, in [0, 1], of the shape of x; (nan,
        0, 1) where n = 0.
    """
    x, n = np.asarray(x, dtype=np.float64), np.asarray(n, dtype=np.float64)
    down, up = np.floor(x + _ROUNDING), np.ceil(x - _ROUNDING)
    alpha = 1.0 - confidence
    empty = n <= 0
    some, short = (down > 0) & ~empty, (up < n) & ~empty
    low = np.where(
        some, beta.ppf(alpha, np.maximum(down, 1), np.maximum(n - down + 1, 1)), 0.0
    )
    high = np.where(short, beta.ppf(1 - alpha, up + 1, np.maximum(n - up, 1)), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(empty, np.nan, x / n)
    return share[()], low[()], high[()]


def verdict(p_yes: float, p_no: float, alpha: float) -> bool | None:
    """Return whether a share reaches its target beyond the error of sampling.

    Args:
        p_yes: The p-value of "the share reaches the target"
            (share_test, or corrected by false_discovery).
        p_no: The p-value of "the share is under the target".
        alpha: The level, 1 - confidence, or less.

    Returns:
        True when p_yes <= alpha, False when p_no <= alpha, None
        (undecided) otherwise; never both, as p_yes + p_no >= 1.
    """
    if p_yes <= alpha:
        return True
    if p_no <= alpha:
        return False
    return None


def false_discovery(p: Any) -> np.ndarray:
    """Return the p-values corrected by Benjamini and Hochberg's procedure.

    A test is decided when its corrected p-value is at most q: the
    expected share of false decisions among the decided ones is then at
    most q, for independent or positively dependent tests.

    Args:
        p: The p-values of one family, in [0, 1] (scipy refuses any
            other), shape (m,).

    Returns:
        The corrected p-values, shape (m,), in [0, 1]; empty for an
        empty family.
    """
    p = np.asarray(p, dtype=np.float64)
    if p.size == 0:
        return p.copy()
    return false_discovery_control(p, method="bh")


def min_rows_cases(
    tau: float, confidence: float, power: float
) -> dict[tuple[float, str], int]:
    """Return, per threshold and side, the fewest rows on which the test reaches the power asked.

    The report tests a share of a node's rows against two thresholds t,
    tau and one half, with the one-sided exact binomial tests of
    share_test at alpha = 1 - confidence: "yes" (the share reaches t)
    and "no" (it is under t). The power of "yes" on n rows is the
    probability that it decides when the share is t + tau, that of
    "no" when it is t - tau. The power of an exact test is a saw in n,
    so a case asks for the fewest n from which the power is at least
    power on every n' in [n, 2 n], the rows of A a cell holds
    (src.cells.class_cells). It is the exact test's version of the rows
    on which a share tau away from a threshold is decided.

    Args:
        tau: The threshold, in (0, 0.5].
        confidence: The level, in (0.5, 1).
        power: The power asked, in (0, 1).

    Returns:
        The rows, >= 1, by (t, side) for t in (tau, 0.5) and side in
        ("yes", "no") (44, 29, 85 and 85 at tau 0.1, confidence 0.95 and
        power 0.5).
    """
    alpha = 1.0 - confidence
    cases = {}
    for t in (tau, 0.5):
        for side in ("yes", "no"):
            top = 64
            while True:
                reached = _powers(t, tau, side, alpha, 2 * top) >= power
                # first n with every n' in [n, 2n] reached, n' <= 2 top
                found = [n for n in range(1, top + 1) if reached[n - 1 : 2 * n].all()]
                if found:
                    cases[(t, side)] = found[0]
                    break
                top *= 2
    return cases


def min_rows(tau: float, confidence: float, power: float) -> int:
    """Return the fewest rows of A of a cell: the most of min_rows_cases.

    Args:
        tau: The threshold, in (0, 0.5].
        confidence: The level, in (0.5, 1).
        power: The power asked, in (0, 1).

    Returns:
        The rows, >= 1 (85 at tau 0.1, confidence 0.95 and power 0.5).
    """
    return max(min_rows_cases(tau, confidence, power).values())


def _powers(t: float, tau: float, side: str, alpha: float, top: int) -> np.ndarray:
    """Return the power of one test on n = 1 .. top rows, shape (top,)."""
    out = np.zeros(top)
    for n in range(1, top + 1):
        x = np.arange(n + 1)
        if side == "yes":
            decided = binom.sf(x - 1, n, t) <= alpha
            out[n - 1] = binom.sf(x[decided][0] - 1, n, t + tau) if decided.any() else 0
        else:
            decided = binom.cdf(x, n, t) <= alpha
            out[n - 1] = binom.cdf(x[decided][-1], n, t - tau) if decided.any() else 0
    return out


def distance_parts(X: np.ndarray, R: np.ndarray, owner: np.ndarray) -> np.ndarray:
    """Return, per row, the part of its squared distance to its nearest row of a rival class that every column carries.

    The squared euclidean distance between a row and its nearest row of
    a rival class (nearest_rivals) is the sum, over the original columns, of the
    squared differences on their point columns (a numeric column one, a
    categorical its one-hot slots). The part of a column is its share of
    that sum: the parts of a row add up to 1.

    Args:
        X: The points of the rows, shape (q, d) float64.
        R: The points of their nearest rows of the rival class, shape
            (q, d) float64.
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
    """Return, per row, the column that carries at least half of its squared distance to its nearest row of a rival class.

    The squared euclidean distance between a row and its nearest row of
    a rival class (nearest_rivals) is the sum, over the original columns, of the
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
        R: The points of their nearest rows of the rival class, shape
            (q, d) float64.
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
    built: np.ndarray,
    rival: np.ndarray,
    column: np.ndarray,
    parts: np.ndarray,
) -> list[tuple[int, int, int, int, int, float]]:
    """Return, per cell, rival class and column, its rows read that column sets apart from their nearest row of that class, per half, and the distance it carries.

    Args:
        cell: The cell of every row of the dataset, shape (n,).
        rows: Rows read, each compared with its nearest row of one rival
            class, shape (q,); a row comes once per class it is compared
            with.
        built: Whether each is in half A, shape (q,), bool.
        rival: The class each is compared with, shape (q,).
        column: The column that carries the distance of each to its
            nearest row of that class (dominant_columns), shape (q,), -1
            for none.
        parts: The part of that distance every column carries
            (distance_parts), shape (q, c).

    Returns:
        (cell, rival class, column, rows of A, rows of B, distance),
        sorted: of the cell's rows compared with the class, those of
        each half whose distance the column carries (at least half), and
        the sum, over all of them, of the parts of their distances the
        column carries (in rows: the parts of a row add up to 1). One
        entry per column with a part above 0; none for a row equal to
        its nearest row of the class.
    """
    rows = np.asarray(rows, dtype=np.int64)
    built = np.asarray(built, dtype=bool)
    rival, column = np.asarray(rival, dtype=np.int64), np.asarray(
        column, dtype=np.int64
    )
    parts = np.asarray(parts, dtype=np.float64)
    if not len(rows):
        return []
    keys = np.stack([np.asarray(cell)[rows], rival], axis=1)
    groups, at = np.unique(keys, axis=0, return_inverse=True)
    at = at.ravel()
    distance = np.zeros((len(groups), parts.shape[1]))
    np.add.at(distance, at, parts)
    counted = np.zeros((len(groups), parts.shape[1], 2))  # per half: A, then B
    carried = column >= 0
    half = (~built[carried]).astype(np.int64)
    np.add.at(counted, (at[carried], column[carried], half), 1.0)
    return [
        (
            int(groups[g, 0]),
            int(groups[g, 1]),
            int(j),
            int(counted[g, j, 0]),
            int(counted[g, j, 1]),
            float(distance[g, j]),
        )
        for g, j in zip(*np.nonzero(distance > 0))
    ]


def near_copies(keys: np.ndarray) -> np.ndarray:
    """Return whether each row has a near copy: another row with its key.

    The key (data.row_key) is of the label and of the features, numbers
    rounded to a few significant digits (data.round_significant) and
    categorical values as they are, never of the copies: two rows of a
    class with one key differ only past those digits. The rows are
    distinct, so a near copy is no copy in the CSV (duplicates).

    Args:
        keys: The key of every row, uint64, shape (n, 2).

    Returns:
        Shape (n,), bool.
    """
    copies = group_copies(keys)
    return copies.copies[copies.group] > 1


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


def entries(
    own: int, n_classes: int, tau: float
) -> list[tuple[str, int | None, float]]:
    """Return the entries of a region of class own: a defect against a target, with its threshold.

    In the order of DEFECTS, the targets ascending: invalid_values,
    duplicates, label_conflict and low_variability against no class, at
    tau; against every other class k, minority_overlap at one half,
    majority_overlap at tau and single_feature_cut at one half.

    Args:
        own: The class code of the region.
        n_classes: The number of classes.
        tau: The threshold, in (0, 0.5].

    Returns:
        (defect, target, threshold): the target a class code, None for a
        defect against no class.
    """
    others = [k for k in range(n_classes) if k != own]
    return [
        *((d, None, tau) for d in STRUCTURAL),
        *(("minority_overlap", k, 0.5) for k in others),
        *(("majority_overlap", k, tau) for k in others),
        *(("single_feature_cut", k, 0.5) for k in others),
        ("low_variability", None, tau),
    ]


def entry_counts(
    counts: Counts, defect: str, target: int | None
) -> tuple[np.ndarray, np.ndarray]:
    """Return the rows with the property of an entry, and the rows, of g groups.

    invalid_values counts missing, duplicates copied, label_conflict
    conflict and low_variability near, of rows; minority_overlap and
    majority_overlap the rows confused with the target, and
    single_feature_cut those set apart from it by each column, of read.

    Args:
        counts: The counts of the groups.
        defect: A defect of DEFECTS.
        target: The rival class of an entry of OVERLAP or
            single_feature_cut, None for the others.

    Returns:
        x, shape (g,), or (g, columns) for single_feature_cut, and n,
        shape (g,).

    Raises:
        ValueError: When the defect is none of DEFECTS.
    """
    fact = {
        "invalid_values": counts.missing,
        "duplicates": counts.copied,
        "label_conflict": counts.conflict,
        "low_variability": counts.near,
    }
    if defect in fact:
        return np.asarray(fact[defect], dtype=np.float64), np.asarray(counts.rows)
    if defect in OVERLAP:
        return np.asarray(counts.confused[:, target]), np.asarray(counts.read)
    if defect == "single_feature_cut":
        return np.asarray(counts.shortcut[:, target, :]), np.asarray(counts.read)
    raise ValueError(f"unknown defect {defect!r}")


def entry_test(
    x: np.ndarray, n: np.ndarray, threshold: float, column: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the p-values of an entry on g groups, and the column of its yes.

    A count (x of shape (g,)) is tested by share_test. A count per
    column (single_feature_cut, x of shape (g, c)) says yes on one
    column and no on every column:
    - p_yes is that of the column given, chosen on other rows (the
      column of the most rows of A); with none given (a class not cut:
      no other rows), the least p_yes over the columns times c
      (Bonferroni), on the column of the least;
    - p_no is the most p_no over the columns: every column is under the
      threshold (an intersection-union test).

    Args:
        x: The rows with the property, shape (g,) or (g, c).
        n: The rows, shape (g,).
        threshold: The threshold, in (0, 1).
        column: For a count per column, the column of the yes of each
            group, shape (g,) int64; None to choose it here. Unread for
            a count.

    Returns:
        p_yes and p_no, shape (g,), in [0, 1], (1, 1) where n = 0; and
        the column of the yes, shape (g,) int64, -1 for a count.
    """
    x, n = np.asarray(x, dtype=np.float64), np.asarray(n, dtype=np.float64)
    at = np.arange(len(n))
    if x.ndim == 1:
        p_yes, p_no = share_test(x, n, threshold)
        none = np.full(len(n), -1, dtype=np.int64)
        return np.atleast_1d(p_yes), np.atleast_1d(p_no), none
    columns_yes, columns_no = share_test(x, n[:, None], threshold)
    columns_yes, columns_no = np.atleast_2d(columns_yes), np.atleast_2d(columns_no)
    p_no = columns_no.max(axis=1)
    if column is None:  # no other rows chose it: the least, against every column
        column = columns_yes.argmin(axis=1)
        p_yes = np.minimum(1.0, columns_yes[at, column] * x.shape[1])
    else:
        column = np.asarray(column, dtype=np.int64)
        p_yes = columns_yes[at, column]
    return p_yes, p_no, column.astype(np.int64)


def node_verdicts(
    counts: Counts, own: int, tau: float, alpha: float
) -> list[dict[tuple[str, int | None], bool | None]]:
    """Return, per group, the verdict of every entry on these counts.

    Every entry of the class (entries) is tested on its counts
    (entry_counts, entry_test), single_feature_cut on the column of the
    most rows of the group, which the group so chooses itself: the
    report reads these verdicts on the rows of A only, to build the
    regions (at alpha over the nodes of the cut) and to screen the yes
    it tests on other rows (at alpha).

    Args:
        counts: The counts of g groups of class own, on one set of rows.
        own: Their class code.
        tau: The threshold, in (0, 0.5].
        alpha: The level of the tests, in (0, 0.5).

    Returns:
        Per group, by (defect, class code or None), True, False or None
        (undecided).
    """
    found: list[dict[tuple[str, int | None], bool | None]] = [
        {} for _ in range(len(counts.rows))
    ]
    for defect, target, threshold in entries(own, counts.confused.shape[1], tau):
        x, n = entry_counts(counts, defect, target)
        column = x.argmax(axis=1) if x.ndim == 2 else None
        p_yes, p_no, _ = entry_test(x, n, threshold, column)
        for v, (yes, no) in enumerate(zip(p_yes.tolist(), p_no.tolist())):
            found[v][(defect, target)] = verdict(yes, no, alpha)
    return found


_TIE = 1e-9  # relative tolerance under which two distances tie
_ROUNDING = 1e-9  # slack under which a count is taken as whole
_REFERENCE_ROWS = 16_384  # rows of the dataset nearest_rivals reads at once
_QUERY_ROWS = 2_048  # rows asked nearest_rivals compares at once, on each thread
_WORKERS = 4  # threads of nearest_rivals
