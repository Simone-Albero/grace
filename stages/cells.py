"""Stage cells: each class of the data cut into cells."""

from __future__ import annotations

__all__ = ["run"]

import sqlite3

import numpy as np
import polars as pl

from src import db
from src.cells import CellTree, class_cells, nearest_rows
from src.config import DatasetConfig
from src.graph import sample_halves
from src.quality import min_rows_cases
from stages.paths import (
    assignments_file,
    cell_tree_file,
    cells_file,
    read_classes,
    read_points,
    read_weights,
)

_JOIN_ROWS = 200_000  # rows outside A joined to their nearest row of A at once


def run(cfg: DatasetConfig, conn: sqlite3.Connection, run_id: int) -> None:
    """Read each class on a uniform sample of its rows in two halves, and cut it into cells on half A.

    Reads the points (paths.read_points, on disk: the numbers and the
    categorical slots; every distance from here on is euclidean on
    them) and the copies of every row in the CSV (paths.read_weights),
    only to count n_read: no row weighs more than another in the cut.
    With n_min = method.min_rows (what tau, the confidence and the power
    ask for), per class, ascending: graph.sample_halves of its rows
    (method.cells.max_sample_rows, seed: the rows read, the first of one
    random order of the class, every row of a class with no more and
    with None; half A the even positions of that order, half B the odd
    ones) ->
    - a class with fewer than 4 · n_min rows read is not cut: one cell
      holding every row of the class, no row in A;
    - else cells.class_cells of the rows of A with n_min, and every
      other row of the class (of B, or not read) joins the cell of its
      nearest row of A (cells.nearest_rows, _JOIN_ROWS at a time)
    -> cell id = cell + offset, offset += the class's cells; node id =
    node + node offset.

    Writes to output_dir: cells.parquet (cell, class code, n_rows,
    n_read, n_sampled, n_built), assignments.parquet (row, cell, sampled
    (read) and built (in A) for every row), cell_tree.parquet (node,
    class code, parent (-1 at a root), cell (null at an internal node):
    the cut of every class, nodes in pre-order class by class; one node
    for a class not cut).
    Logs: cells (cell, class name, n_rows, n_read, n_sampled, n_built),
    cell_tree (node, class name, parent, depth (0 at a root), cell,
    n_rows, n_read, n_sampled and n_built of the cells below),
    class_cells (class, cut, n_rows, n_read, n_sampled, n_built,
    n_cells), cell_stats (one row: n_cells, min_rows, rows_tau_yes,
    rows_tau_no, rows_half_yes and rows_half_no (quality.min_rows_cases,
    whose most is min_rows), power, max_sample_rows). n_rows counts
    distinct rows, n_read rows of the CSV (the summed copies), n_sampled
    the rows read, n_built the rows of A.
    """
    limits, q = cfg.method.cells, cfg.method.quality
    n_min = cfg.method.min_rows
    points, labels = read_points(cfg)
    weights = read_weights(cfg)
    classes = read_classes(cfg)
    cell = np.empty(len(labels), dtype=np.int64)
    sampled = np.zeros(len(labels), dtype=bool)
    built = np.zeros(len(labels), dtype=bool)
    cell_rows, tree_rows, class_rows, tree_files = [], [], [], []
    offset = node_offset = 0
    for code, name in enumerate(classes):
        rows = np.flatnonzero(labels == code)
        a, b = sample_halves(len(rows), limits.max_sample_rows, cfg.seed)
        sampled[rows[a]] = sampled[rows[b]] = True
        cut = len(a) + len(b) >= 4 * n_min
        if cut:
            mine = rows[a]
            X = np.asarray(points[mine], dtype=np.float64)
            own, tree = class_cells(X, n_min)
            cell[mine] = own + offset
            built[mine] = True
            others = rows[~built[rows]]
            for start in range(0, len(others), _JOIN_ROWS):
                block = others[start : start + _JOIN_ROWS]
                near = nearest_rows(np.asarray(points[block], dtype=np.float64), X)
                cell[block] = own[near] + offset
            k = int(own.max()) + 1
        else:  # too few rows read for two halves of two cells: one cell
            cell[rows] = offset
            tree = CellTree(
                np.array([-1], dtype=np.int64), np.array([0], dtype=np.int64)
            )
            k = 1
        of_class = cell[rows] - offset
        sizes = np.bincount(of_class, minlength=k)
        reads = np.bincount(of_class, weights=weights[rows], minlength=k)
        n_sampled = np.bincount(of_class[sampled[rows]], minlength=k)
        n_built = np.bincount(of_class[built[rows]], minlength=k)
        cell_rows += [
            {
                "cell": offset + c,
                "class": name,
                "n_rows": int(sizes[c]),
                "n_read": float(reads[c]),
                "n_sampled": int(n_sampled[c]),
                "n_built": int(n_built[c]),
            }
            for c in range(k)
        ]
        tree_rows += _tree_rows(
            tree, sizes, reads, n_sampled, n_built, name, offset, node_offset
        )
        tree_files.append(
            pl.DataFrame(
                {
                    "node": node_offset + np.arange(len(tree.parent)),
                    "class": np.full(len(tree.parent), code),
                    "parent": np.where(tree.parent >= 0, tree.parent + node_offset, -1),
                    "cell": pl.Series(
                        [int(c) + offset if c >= 0 else None for c in tree.cell],
                        dtype=pl.Int64,
                    ),
                }
            )
        )
        class_rows.append(
            {
                "class": name,
                "cut": cut,
                "n_rows": len(rows),
                "n_read": float(weights[rows].sum()),
                "n_sampled": len(a) + len(b),
                "n_built": int(n_built.sum()),
                "n_cells": k,
            }
        )
        shown = f"rows of A {n_built.min()}-{int(np.median(n_built))}-{n_built.max()}"
        print(
            f"[cells] {name}: {len(rows)} rows, {len(a) + len(b)} read -> {k} cells "
            f"({shown if cut else 'not cut'})",
            flush=True,
        )
        offset += k
        node_offset += len(tree.parent)

    pl.DataFrame(
        {
            "cell": [r["cell"] for r in cell_rows],
            "class": [classes.index(r["class"]) for r in cell_rows],
            **{
                key: [r[key] for r in cell_rows]
                for key in ("n_rows", "n_read", "n_sampled", "n_built")
            },
        }
    ).write_parquet(cells_file(cfg))
    pl.DataFrame(
        {"row": np.arange(len(cell)), "cell": cell, "sampled": sampled, "built": built}
    ).write_parquet(assignments_file(cfg))
    pl.concat(tree_files).write_parquet(cell_tree_file(cfg))
    print(f"[cells] saved {offset} cells", flush=True)

    cases = min_rows_cases(q.tau, q.confidence, q.power)
    db.log_table(conn, run_id, "cells", cell_rows)
    db.log_table(conn, run_id, "cell_tree", tree_rows)
    db.log_table(conn, run_id, "class_cells", class_rows)
    db.log_table(
        conn,
        run_id,
        "cell_stats",
        [
            {
                "n_cells": offset,
                "min_rows": n_min,
                **{
                    f"rows_{name}_{side}": cases[(t, side)]
                    for t, name in ((q.tau, "tau"), (0.5, "half"))
                    for side in ("yes", "no")
                },
                "power": q.power,
                "max_sample_rows": limits.max_sample_rows,
            }
        ],
    )


def _tree_rows(
    tree: CellTree,
    sizes: np.ndarray,
    reads: np.ndarray,
    n_sampled: np.ndarray,
    n_built: np.ndarray,
    name: str,
    cell_offset: int,
    node_offset: int,
) -> list[dict]:
    """Return the cell_tree rows of one class: each node counts the rows of the cells below it.

    Args:
        tree: The cut of the class.
        sizes: Per cell of the class, its distinct rows.
        reads: Per cell, its CSV rows.
        n_sampled: Per cell, its rows read.
        n_built: Per cell, its rows of A.
        name: The class name.
        cell_offset: The id of the class's first cell.
        node_offset: The id of the class's first node.
    """
    k = len(tree.parent)
    leaf = tree.cell >= 0
    counts = {"n_rows": sizes, "n_read": reads, "n_sampled": n_sampled}
    counts["n_built"] = n_built
    summed = {key: np.zeros(k) for key in counts}
    for key, per_cell in counts.items():
        summed[key][leaf] = per_cell[tree.cell[leaf]]
        # Pre-order: walking back adds each finished node into its parent.
        for node in range(k - 1, 0, -1):
            summed[key][tree.parent[node]] += summed[key][node]
    depth = np.zeros(k, dtype=np.int64)
    for node in range(1, k):
        depth[node] = depth[tree.parent[node]] + 1
    return [
        {
            "node": node_offset + node,
            "class": name,
            "parent": node_offset + int(parent) if parent >= 0 else -1,
            "depth": int(depth[node]),
            "cell": cell_offset + int(cell) if cell >= 0 else None,
            "n_rows": int(summed["n_rows"][node]),
            "n_read": float(summed["n_read"][node]),
            "n_sampled": int(summed["n_sampled"][node]),
            "n_built": int(summed["n_built"][node]),
        }
        for node, (parent, cell) in enumerate(zip(tree.parent, tree.cell))
    ]
