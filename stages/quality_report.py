"""Stage quality_report: the counts of every cell on its rows of half A, of half B and on all its rows, then the verdicts of the regions."""

from __future__ import annotations

__all__ = ["run"]

import json
import sqlite3
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import polars as pl

from src import db
from src.config import DatasetConfig
from src.data import DUPLICATES, KINDS, LABEL, feature_cols, round_significant, row_key
from src.provenance import (
    KEYS,
    TIME,
    concentration,
    key_coincidence,
    same_flow,
    time_nearness,
)
from src.quality import (
    DEFECTS,
    confusion,
    distance_parts,
    dominant_columns,
    invalid_values,
    min_rows_cases,
    near_copies,
    nearest_rivals,
    node_sums,
    rival_counts,
    shortcut_rows,
)
from src.report import COUNTS, judge
from stages.paths import (
    assignments_file,
    cell_tree_file,
    cells_file,
    data_blocks,
    need,
    prepared_columns,
    provenance_file,
    read_classes,
    read_conflicts,
    read_points,
    read_unparsable,
    read_weights,
    rivals_file,
)


def run(cfg: DatasetConfig, conn: sqlite3.Connection, run_id: int) -> None:
    """Count every cell on its rows of half A, of half B and on all its rows, and judge the regions at quality.tau and quality.confidence.

    The rows read are the uniform sample of each class stage cells drew
    (assignments.parquet: sampled, and built for the rows of half A,
    which built the cells): the properties searched among the rows
    (their nearest rows) are known for them only, the facts of a row (a
    null or invalid value, a copy in the CSV, a label conflict, a near
    copy) for every row. Reads the points (paths.read_points, as stage
    cells), cells.parquet, assignments.parquet and cell_tree.parquet,
    which must be of the same rows ("run cells again" otherwise), the
    copies of every row (paths.read_weights), the cells stage clean could
    not read as numbers (paths.read_unparsable) and the conflict groups
    of clean (paths.read_conflicts). With q = method.quality. Order:
    1. quality.nearest_rivals of the rows read against every row, per
       class, and quality.confusion, written to rivals.parquet
       (paths.rivals_file: the costliest measure, kept so that nothing
       downstream searches it again) -> quality.rival_counts per cell
       and rival class, per half;
    2. per rival class k, quality.dominant_columns and
       quality.distance_parts of every row read of another class and
       its nearest row of k (read or not: the points of every row), on
       the original columns of paths.prepared_columns ->
       quality.shortcut_rows per cell, per half;
    3. one pass over every row of the data file, a block at a time
       (_row_facts): its null and invalid values and the key of its
       near copies -> quality.near_copies; the rows in a conflict group
       and the classes of their groups;
    4. per cell, the counts of src.report.COUNTS (_counts);
    5. with cfg.provenance, on provenance.parquet (every row of the CSV,
       with the row of the data file it is a copy of; "run clean again"
       when they disagree), per key provenance.key_coincidence and, with
       a time, provenance.time_nearness, each with the nearest row of
       another class (_nearest_rival) and, the control, the nearest own
       row of the rows read, and provenance.same_flow of the rows read;
    6. src.report.judge at q.tau and q.confidence, where every verdict
       is read (tau enters the measures only through the cells, sized on
       it) -> with cfg.provenance, provenance.concentration of each key
       over all the CSV rows of each region.

    Logs:
    - quality_rivals: one row per cell and rival class with a row
      confused or tied: cell, region, class, rival_class, rival_cells
      and rival_regions (JSON lists: the cells of the nearest rows of
      the rival class of its rows confused with it, and their regions),
      confused_a and tied_a (its rows of A confused, tied with the
      class), confused_b and tied_b (of B).
    - quality_shortcuts: one row per cell, rival class and column with a
      part of a distance: cell, region, class, rival_class, column,
      rows_a and rows_b (its rows of A, of B, whose squared distance to
      their nearest row of the rival class the column carries, at least
      half of it) and distance (over its rows read, the sum of the parts
      of their squared distances to their nearest row of the class the
      column carries, in rows: it ranks the columns by what sets the
      cell apart from the class, and decides no verdict).
    - quality_branches: node, class, parent, cell as in
      cell_tree.parquet, then n_rows and n_read of the rows read below
      the node.
    - quality_cells: cell, region, class, src.report.COUNTS, n_duplicates
      (all_read - all_rows: its CSV rows that repeat a row),
      conflict_with (the classes of the groups of its conflicting rows,
      joined by ","); with cfg.provenance, per configured key of
      provenance.KEYS <key>_same, <key>_own and <key>_chance (the sums
      over its rows read of provenance.key_coincidence) and <key>_n (its
      rows read summed, known for the row and both neighbours), with a
      time time_near, time_near_own and time_n (the same of
      provenance.time_nearness), and flow_copies and flow_n
      (provenance.same_flow summed over its rows read). Counts only: the
      verdicts are the regions'.
    - quality_entries, quality_regions (with cfg.provenance, per key
      <key>_n_values, <key>_top and <key>_top_share:
      provenance.concentration over all its CSV rows) and
      quality_classes: src.report.judge's.
    - cell_missing (cell, region, column, kind, n_rows, n_read: the null
      and invalid cells of every row; no row without one),
      label_conflict_groups (group, row, class, cell, region, n_read:
      every row in a group), quality_stats (one row: src.report.judge's,
      then n_min, rows_tau_yes, rows_tau_no, rows_half_yes,
      rows_half_no (quality.min_rows_cases), power, near_copy_digits,
      n_rivals (the rows of quality_rivals), n_groups (of the dataset),
      n_cells, n_sampled (the rows read), n_built (the rows of A) and
      n_whole (the classes read whole: every row of them read)).

    n_rows counts distinct rows, n_read rows of the CSV.
    """
    q = cfg.method.quality
    classes = read_classes(cfg)
    cells = pl.read_parquet(need(cells_file(cfg), "cells")).sort("cell")
    assignments = pl.read_parquet(need(assignments_file(cfg), "cells")).sort("row")
    tree = pl.read_parquet(need(cell_tree_file(cfg), "cells")).sort("node")
    cell = assignments["cell"].to_numpy()
    sampled = assignments["sampled"].to_numpy()
    read = np.flatnonzero(sampled)
    built = assignments["built"].to_numpy()[read]
    cell_class = cells["class"].to_numpy()
    m, n_classes = len(cell_class), len(classes)
    weights = read_weights(cfg)
    points, labels = read_points(cfg)
    if len(cell) != len(labels) or not np.array_equal(cell_class[cell], labels):
        raise ValueError("the cells were cut on other data: run cells again")
    nearest, distance = nearest_rivals(points, labels, read, n_classes)
    own = labels[read]
    confused, tied = confusion(distance, own)
    pl.DataFrame(
        {
            "row": np.repeat(read, n_classes),
            "class": np.tile(np.arange(n_classes), len(read)),
            "nearest": nearest.ravel(),
            "distance": distance.ravel(),
            "confused": confused.ravel(),
            "tied": tied.ravel(),
        }
    ).write_parquet(rivals_file(cfg))
    rivals = rival_counts(cell, read, built, nearest, confused, tied)
    print(
        f"[quality_report] nearest rows of every class of {len(read)} rows read "
        f"among {len(cell)} found: {int(confused.any(axis=1).sum())} confused "
        f"with a class",
        flush=True,
    )
    n_read = np.bincount(cell[read], weights=weights[read], minlength=m)
    branches = _branches(tree, read, cell, n_read)
    columns = list(dict.fromkeys(prepared_columns(cfg)))
    shortcuts = _shortcuts(cfg, points, read, built, labels, cell, nearest, classes)
    print(
        f"[quality_report] {len(shortcuts)} cells, rival classes and columns "
        f"that set rows apart",
        flush=True,
    )
    facts = _row_facts(cfg, cell, weights)
    groups = read_conflicts(cfg, len(labels))
    counts = _counts(cell, read, built, weights, facts, groups, m)
    conflict_with = _conflict_with(cell, labels, groups)
    print(
        f"[quality_report] every row: {int(facts.invalid.sum())} invalid, "
        f"{int(facts.near.sum())} with a near copy, {int((groups >= 0).sum())} "
        f"in a label conflict",
        flush=True,
    )

    has_provenance = False
    measured = [{} for _ in range(m)]
    if cfg.provenance is not None:
        rival_row = _nearest_rival(nearest, distance, own)
        own_row = nearest[np.arange(len(read)), own]
        has_provenance, measured = _provenance(
            cfg, cell, labels, weights, read, rival_row, own_row
        )
    rival_rows = [_rival_row(rival, cell_class, classes) for rival in rivals]
    cell_rows = [
        _cell_row(c, cell_class, classes, counts, conflict_with, measured[c])
        for c in range(m)
    ]
    judged = judge(
        cell_rows,
        rival_rows,
        shortcuts,
        branches,
        classes,
        columns,
        q.tau,
        q.confidence,
    )
    region = np.array([row["region"] for row in judged.cells], dtype=np.int64)
    regions = judged.regions
    if has_provenance:
        regions = _hosts(cfg, cell, region, regions)
    found_defects = {d: judged.stats[f"regions_{d}"] for d in DEFECTS}
    print(
        f"[quality_report] {len(judged.cells)} cells merged into {len(regions)} "
        f"regions ({judged.stats['n_uncut']} classes not cut); "
        f"regions by defect: {found_defects}",
        flush=True,
    )
    db.log_table(conn, run_id, "quality_rivals", judged.rivals)
    db.log_table(conn, run_id, "quality_shortcuts", judged.shortcuts)
    db.log_table(conn, run_id, "quality_branches", branches.to_dicts())
    db.log_table(conn, run_id, "quality_cells", judged.cells)
    db.log_table(conn, run_id, "quality_entries", judged.entries)
    db.log_table(conn, run_id, "quality_regions", regions)
    db.log_table(conn, run_id, "quality_classes", judged.classes)
    db.log_table(conn, run_id, "cell_missing", _missing_rows(facts.missing, region))
    in_group = np.flatnonzero(groups >= 0)
    db.log_table(
        conn,
        run_id,
        "label_conflict_groups",
        [
            {
                "group": int(groups[row]),
                "row": int(row),
                "class": classes[labels[row]],
                "cell": int(cell[row]),
                "region": int(region[cell[row]]),
                "n_read": float(weights[row]),
            }
            for row in in_group.tolist()
        ],
    )
    cases = min_rows_cases(q.tau, q.confidence, q.power)
    whole = np.bincount(labels[sampled], minlength=n_classes)
    db.log_table(
        conn,
        run_id,
        "quality_stats",
        [
            {
                **judged.stats,
                "n_min": cfg.method.min_rows,
                **{
                    f"rows_{name}_{side}": cases[(t, side)]
                    for t, name in ((q.tau, "tau"), (0.5, "half"))
                    for side in ("yes", "no")
                },
                "power": q.power,
                "near_copy_digits": q.near_copy_digits,
                "n_rivals": len(rivals),
                "n_groups": int(groups.max()) + 1,
                "n_cells": len(judged.cells),
                "n_sampled": len(read),
                "n_built": int(built.sum()),
                "n_whole": int(
                    (whole == np.bincount(labels, minlength=n_classes)).sum()
                ),
            }
        ],
    )


@dataclass(frozen=True)
class _Facts:
    """The facts of every row of the data file, found in one pass over it.

    Attributes:
        kinds: Per kind of data.KINDS, whether each row has a value of
            that kind, shape (n,) bool.
        invalid: Whether each row has a null or invalid value of any
            kind, shape (n,) bool.
        near: Whether each row has a near copy in its class
            (quality.near_copies), shape (n,) bool.
        missing: The null and invalid cells per cell, column and kind:
            columns cell, column, kind, n_rows and n_read (the rows with
            one, and their CSV rows), sorted by cell, column and kind.
    """

    kinds: dict[str, np.ndarray]
    invalid: np.ndarray
    near: np.ndarray
    missing: pl.DataFrame


def _row_facts(cfg: DatasetConfig, cell: np.ndarray, weights: np.ndarray) -> _Facts:
    """Return the facts of every row, in one pass over the data file a block at a time.

    Per block (paths.data_blocks): quality.invalid_values of its
    features (with the cells of paths.read_unparsable in it), counted per
    cell, column and kind; and the key of every row: data.row_key of the
    label and of the features of data.feature_cols, numbers rounded to
    method.quality.near_copy_digits significant digits
    (data.round_significant), categorical values as they are, a null
    equal only to a null, never DUPLICATES. quality.near_copies of the
    keys of every row, at the end.

    Args:
        cfg: The dataset config.
        cell: The cell of every row of the data file, shape (n,).
        weights: The copies of every row in the CSV, shape (n,).

    Returns:
        The _Facts.
    """
    digits = cfg.method.quality.near_copy_digits
    unparsable = read_unparsable(cfg).sort("row")
    marked = unparsable["row"].to_numpy()
    n = len(cell)
    kinds = {kind: np.zeros(n, dtype=bool) for kind in KINDS}
    keys = np.empty((n, 2), dtype=np.uint64)
    parts = []
    start = 0
    for block in data_blocks(cfg):
        stop = start + block.height
        features = block.drop(DUPLICATES, LABEL)
        first, last = np.searchsorted(marked, [start, stop])
        here = unparsable[int(first) : int(last)].with_columns(
            row=pl.col("row").cast(pl.Int64) - start
        )
        found = invalid_values(features, here)
        if found.height:
            rows = found["row"].to_numpy() + start
            kind = found["kind"].to_numpy()
            for name in KINDS:
                kinds[name][rows[kind == name]] = True
            parts.append(
                found.with_columns(
                    cell=pl.Series(cell[rows]), weight=pl.Series(weights[rows])
                )
                .group_by("cell", "column", "kind")
                .agg(n_rows=pl.len(), n_read=pl.col("weight").sum().cast(pl.Float64))
            )
        named = feature_cols(features.columns, cfg.num_cols, cfg.cat_cols)
        rounded = block.select(
            LABEL,
            *(round_significant(pl.col(c).cast(pl.Float64), digits) for c in named.num),
            *named.cat,
        )
        keys[start:stop] = rounded.select(row_key(rounded.columns)).to_numpy()
        start = stop
    schema = {"cell": pl.Int64, "column": pl.String, "kind": pl.String}
    schema |= {"n_rows": pl.UInt32, "n_read": pl.Float64}
    missing = pl.DataFrame(schema=schema)
    if parts:
        missing = (
            pl.concat(parts, how="vertical_relaxed")
            .group_by("cell", "column", "kind")
            .agg(pl.col("n_rows").sum(), pl.col("n_read").sum())
            .sort("cell", "column", "kind")
        )
    invalid = np.zeros(n, dtype=bool)
    for flags in kinds.values():
        invalid |= flags
    return _Facts(kinds=kinds, invalid=invalid, near=near_copies(keys), missing=missing)


def _nearest_rival(
    nearest: np.ndarray, distance: np.ndarray, own: np.ndarray
) -> np.ndarray:
    """Return, per row read, its nearest row of another class, the one the provenance compares it with.

    Args:
        nearest: Per row read and class, its nearest row of the class
            (quality.nearest_rivals), shape (q, classes), -1 for none.
        distance: The distance to it, shape (q, classes), inf for none.
        own: The class code of every row read, shape (q,).

    Returns:
        Shape (q,) int64: of the other classes at the least distance,
        the row of the lowest code; -1 when no other class has a row.
    """
    at = np.arange(len(own))
    other = np.array(distance, dtype=np.float64)
    other[at, own] = np.inf
    k = other.argmin(axis=1)  # of equal distances, the lowest code
    return np.where(np.isfinite(other[at, k]), nearest[at, k], -1).astype(np.int64)


def _shortcuts(
    cfg: DatasetConfig,
    points: np.ndarray,
    read: np.ndarray,
    built: np.ndarray,
    labels: np.ndarray,
    cell: np.ndarray,
    nearest: np.ndarray,
    classes: list[str],
) -> list[dict]:
    """Return the quality_shortcuts rows, without their region.

    Per rival class k: the rows read of another class with a row of k,
    quality.dominant_columns and quality.distance_parts of them and of
    their nearest rows of k on the original columns of
    paths.prepared_columns, then quality.shortcut_rows; one class at a
    time, so that the parts of one class only are held.

    Args:
        cfg: The dataset config.
        points: The points of every row (paths.read_points).
        read: The rows read, ascending, shape (q,).
        built: Whether each is in half A, shape (q,).
        labels: The class code of every row, shape (n,).
        cell: The cell of every row, shape (n,).
        nearest: Per row read and class, its nearest row of the class
            (quality.nearest_rivals), shape (q, classes), -1 for none.
        classes: The class names, by code.

    Returns:
        One row per cell, rival class and column with a part of a
        distance: cell, class, rival_class, column (its name), rows_a,
        rows_b and distance.
    """
    names = prepared_columns(cfg)
    columns = list(dict.fromkeys(names))
    owner = np.array([columns.index(name) for name in names], dtype=np.int64)
    cell_class = np.zeros(int(cell.max()) + 1, dtype=np.int64)
    cell_class[cell] = labels
    X = np.asarray(points[read], dtype=np.float64)
    own = labels[read]
    found = []
    for k in range(len(classes)):
        has = (own != k) & (nearest[:, k] >= 0)
        if not has.any():
            continue
        R = np.asarray(points[nearest[has, k]], dtype=np.float64)
        column = dominant_columns(X[has], R, owner)
        parts = distance_parts(X[has], R, owner)
        rival = np.full(int(has.sum()), k, dtype=np.int64)
        found += shortcut_rows(cell, read[has], built[has], rival, column, parts)
        del R, parts
    return [
        {
            "cell": c,
            "class": classes[cell_class[c]],
            "rival_class": classes[k],
            "column": columns[j],
            "rows_a": a,
            "rows_b": b,
            "distance": d,
        }
        for c, k, j, a, b, d in sorted(found)
    ]


def _counts(
    cell: np.ndarray,
    read: np.ndarray,
    built: np.ndarray,
    weights: np.ndarray,
    facts: _Facts,
    groups: np.ndarray,
    m: int,
) -> dict[str, np.ndarray]:
    """Return, per cell, the counts of src.report.COUNTS.

    Args:
        cell: The cell of every row, shape (n,).
        read: The rows read, ascending, shape (q,).
        built: Whether each row read is in half A, shape (q,).
        weights: The copies of every row in the CSV, shape (n,).
        facts: The facts of every row (_row_facts).
        groups: The conflict group of every row (paths.read_conflicts),
            -1 for none, shape (n,).
        m: The number of cells.

    Returns:
        By name of COUNTS, shape (m,).
    """
    a, b = read[built], read[~built]

    def per_cell(rows: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(cell[rows], weights=weight, minlength=m)

    every = np.arange(len(cell))
    counts = {
        "rows_a": per_cell(a),
        "rows_b": per_cell(b),
        "n_rows": per_cell(read),
        "n_read": per_cell(read, weights[read]),
        "all_rows": per_cell(every),
        "all_read": per_cell(every, weights),
    }
    flags = {
        "missing": facts.invalid,
        "copied": weights > 1,
        "conflict": groups >= 0,
        "near": facts.near,
    }
    for name, flag in flags.items():
        counts[f"{name}_a"] = per_cell(a[flag[a]])
        counts[f"{name}_all"] = per_cell(every[flag])
    invalid, conflicting = every[facts.invalid], every[groups >= 0]
    counts["missing_read"] = per_cell(invalid, weights[invalid])
    counts["conflict_read"] = per_cell(conflicting, weights[conflicting])
    for kind in KINDS:
        counts[f"{kind}_rows"] = per_cell(every[facts.kinds[kind]])
    return counts


def _conflict_with(
    cell: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> dict[int, set[int]]:
    """Return, per cell, the other classes of the conflict groups of its rows (every row, read or not)."""
    members = np.flatnonzero(groups >= 0)
    found = pl.DataFrame(
        {"cell": cell[members], "group": groups[members], "cls": labels[members]}
    )
    of_group = dict(found.group_by("group").agg(pl.col("cls").unique()).iter_rows())
    out: dict[int, set[int]] = defaultdict(set)
    for c, group, own in found.unique().iter_rows():
        out[int(c)].update(int(k) for k in of_group[group] if k != own)
    return out


def _rival_row(rival: tuple, cell_class: np.ndarray, classes: list[str]) -> dict:
    """Return the quality_rivals row of an entry of quality.rival_counts, without the regions (src.report.judge)."""
    own, k, others, confused_a, tied_a, confused_b, tied_b = rival
    return {
        "cell": own,
        "class": classes[cell_class[own]],
        "rival_class": classes[k],
        "rival_cells": json.dumps(others),
        "confused_a": confused_a,
        "tied_a": tied_a,
        "confused_b": confused_b,
        "tied_b": tied_b,
    }


def _cell_row(
    c: int,
    cell_class: np.ndarray,
    classes: list[str],
    counts: dict[str, np.ndarray],
    conflict_with: dict[int, set[int]],
    measured: dict,
) -> dict:
    """Return the quality_cells row of a cell, without its region (src.report.judge): COUNTS, n_duplicates, conflict_with and the provenance sums."""
    own = {key: counts[key][c] for key in COUNTS}
    return {
        "cell": c,
        "class": classes[cell_class[c]],
        **{
            key: float(value) if key.endswith("_read") else int(value)
            for key, value in own.items()
        },
        "n_duplicates": float(own["all_read"] - own["all_rows"]),
        "conflict_with": _names(conflict_with.get(c, set()), classes),
        **measured,
    }


def _missing_rows(missing: pl.DataFrame, region: np.ndarray) -> list[dict]:
    """Return the cell_missing rows: _Facts.missing with the region of every cell after the cell."""
    return (
        missing.with_columns(
            region=pl.Series(region[missing["cell"].to_numpy()], dtype=pl.Int64)
        )
        .select("cell", "region", "column", "kind", "n_rows", "n_read")
        .to_dicts()
    )


def _branches(
    tree: pl.DataFrame,
    rows: np.ndarray,
    cell: np.ndarray,
    n_read: np.ndarray,
) -> pl.DataFrame:
    """Return the quality_branches rows: the cells' tree with the rows read below every node.

    Args:
        tree: The cells' tree (cell_tree.parquet), sorted by node.
        rows: The rows read, shape (q,).
        cell: The cell of every row of the dataset.
        n_read: Per cell, the CSV rows of its rows read, shape (m,).
    """
    at = {v: i for i, v in enumerate(tree["node"].to_list())}
    parent = np.array([at.get(v, -1) for v in tree["parent"].to_list()])
    node_cell = tree["cell"].fill_null(-1).to_numpy()
    n_rows = node_sums(
        parent, node_cell, np.bincount(cell[rows], minlength=len(n_read))
    )
    read = node_sums(parent, node_cell, n_read)
    return tree.select("node", "class", "parent", "cell").with_columns(
        n_rows=pl.Series(n_rows.astype(np.int64)),
        n_read=pl.Series(read.astype(np.float64)),
    )


def _names(codes, classes: list[str]) -> str | None:
    """Return the names of class codes in code order joined by ",", None for none."""
    return ",".join(classes[c] for c in sorted(codes)) or None


def _provenance(
    cfg: DatasetConfig,
    cell: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    read: np.ndarray,
    rival_row: np.ndarray,
    own_row: np.ndarray,
) -> tuple[bool, list[dict]]:
    """Return whether a provenance was read and, per cell, the provenance columns of its quality_cells row.

    Only the CSV rows of the rows read and of their nearest rival and
    own rows are read from provenance.parquet, in streaming.

    Args:
        cfg: The dataset config, with a provenance.
        cell: The cell of every row of the data file.
        labels: The class code of every row of the data file.
        weights: The copies of every row of the data file in the CSV.
        read: The rows read.
        rival_row: The nearest rival row of every row read (-1 for none).
        own_row: The nearest own row of every row read (-1 for none).

    Returns:
        True, and one dict per cell, in cell order: per key of
        provenance.KEYS in the file, <key>_same, <key>_own, <key>_chance
        and <key>_n (provenance.key_coincidence summed over the cell's
        rows read known for the row and both neighbours); with a time,
        time_near, time_near_own and time_n (provenance.time_nearness,
        the same); flow_copies and flow_n (provenance.same_flow summed
        over the cell's rows read).

    Raises:
        ValueError: When provenance.parquet is not of the rows of the
            data file ("run clean again").
    """
    path = need(provenance_file(cfg), "clean")
    of_csv = pl.read_parquet(path, columns=["row"])["row"].to_numpy()
    n, m = len(cell), int(cell.max()) + 1
    if not np.array_equal(np.bincount(of_csv, minlength=n), weights):
        raise ValueError("the provenance is of other rows: run clean again")
    del of_csv
    rival_of, own_of = np.full(n, -1), np.full(n, -1)
    rival_of[read], own_of[read] = rival_row, own_row
    measured = np.zeros(n, dtype=bool)
    measured[read] = True
    needed = np.unique(np.r_[read, rival_row[rival_row >= 0], own_row[own_row >= 0]])
    wanted = pl.Series(needed.astype(np.int64)).implode()
    origin = (
        pl.scan_parquet(path)
        .filter(pl.col("row").cast(pl.Int64).is_in(wanted))
        .collect(engine="streaming")
    )
    row = origin["row"].to_numpy()
    sums: dict[str, np.ndarray] = {}

    def summed(name: str, known: np.ndarray, value: np.ndarray | None) -> None:
        added = None if value is None else value[known]
        sums[name] = np.bincount(cell[known], weights=added, minlength=m)

    for key in KEYS:
        if key not in origin.columns:
            continue
        same, own, chance = key_coincidence(
            row, origin[key], labels, rival_of, own_of, measured
        )
        known = ~np.isnan(same) & ~np.isnan(own)
        summed(f"{key}_same", known, same)
        summed(f"{key}_own", known, own)
        summed(f"{key}_chance", known, chance)
        summed(f"{key}_n", known, None)
    if TIME in origin.columns:
        times = origin[TIME].to_numpy()
        near = time_nearness(row, times, labels, rival_of, False, measured)
        near_own = time_nearness(row, times, labels, own_of, True, measured)
        known = ~np.isnan(near) & ~np.isnan(near_own)
        summed("time_near", known, near)
        summed("time_near_own", known, near_own)
        summed("time_n", known, None)
    repeated, copies = same_flow(origin, n)
    summed("flow_copies", measured, repeated)
    summed("flow_n", measured, copies)
    print(f"[quality_report] provenance of {len(row)} CSV rows measured", flush=True)
    per_cell = [
        {
            name: int(v[c]) if name.endswith("_n") else float(v[c])
            for name, v in sums.items()
        }
        for c in range(m)
    ]
    return True, per_cell


def _hosts(
    cfg: DatasetConfig, cell: np.ndarray, region: np.ndarray, regions: list[dict]
) -> list[dict]:
    """Return the quality_regions rows with the concentration of each key's values over all their CSV rows.

    Per key of provenance.KEYS in provenance.parquet, read one key at a
    time: <key>_n_values, <key>_top and <key>_top_share
    (provenance.concentration).
    """
    path = provenance_file(cfg)
    present = pl.read_parquet_schema(path).names()
    order = {r["region"]: i for i, r in enumerate(regions)}
    of_cell = np.array([order[int(r)] for r in region], dtype=np.int64)
    out = [dict(r) for r in regions]
    for key in KEYS:
        if key not in present:
            continue
        origin = pl.read_parquet(path, columns=["row", key])
        group = of_cell[cell[origin["row"].to_numpy()]]
        found = concentration(group, origin[key], len(regions))
        for i, values in enumerate(found.iter_rows(named=True)):
            out[i].update({f"{key}_{name}": v for name, v in values.items()})
    return out
