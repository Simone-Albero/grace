"""The verdicts of quality_report, at the dataset's tau and confidence.

What quality_report measures depends on tau only through the cells,
sized on it. Per cell it counts, on its rows of half A (the rows that
built its class's cells) and on all its rows, the rows with each fact
every row has (FACTS: a null or invalid value, a copy in the CSV, a
label conflict, a near copy), and on its rows of A and of B (the other
rows read) the rows confused or tied with each rival class and those
set apart from their nearest row of it by each column. judge reads them
once, in the stage: it sums the counts of the cells up each class's
cut, builds the regions on the verdicts of A (src.quality.node_verdicts,
src.cells.merge_nodes), tests every entry of every region on the rows
outside A, corrects the p-values over the dataset (Benjamini and
Hochberg) and writes the rows of the entries, of the regions, of the
classes and of the dataset. The rows that choose a region never judge
it.
"""

from __future__ import annotations

__all__ = ["COUNTS", "FACTS", "Verdicts", "cell_counts", "decide", "held", "judge"]

import json
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import polars as pl

from src.cells import CellTree, merge_nodes
from src.data import KINDS
from src.quality import (
    DEFECTS,
    Counts,
    entries,
    entry_counts,
    entry_test,
    false_discovery,
    node_sums,
    node_verdicts,
    share_interval,
    verdict,
)

FACTS = {
    "invalid_values": "missing",
    "duplicates": "copied",
    "label_conflict": "conflict",
    "low_variability": "near",
}  # the defects whose property every row has, and the name of its count (a field
# of src.quality.Counts)
COUNTS = ("rows_a", "rows_b", "n_rows", "n_read", "all_rows", "all_read")
COUNTS += tuple(f"{fact}_{side}" for fact in FACTS.values() for side in ("a", "all"))
COUNTS += ("missing_read", "conflict_read") + tuple(f"{kind}_rows" for kind in KINDS)
# the counts of a quality_cells row, summed up the cut: rows_a and rows_b the
# rows read of half A and of half B (rows_a = 0 in a class not cut), n_rows
# and n_read the rows read and their CSV rows, all_rows and all_read every row
# of the cell (the rows read and those that joined it, stage cells) and their
# CSV rows; <fact>_a and <fact>_all the rows with the fact, of A and of every
# row; missing_read and conflict_read the CSV rows of every row with a null or
# invalid value, in a label conflict; <kind>_rows every row with a value of
# that kind (data.KINDS)


@dataclass(frozen=True)
class Verdicts:
    """The tables quality_report logs that depend on tau and the confidence.

    Attributes:
        rivals: The quality_rivals rows, with region and rival_regions.
        shortcuts: The quality_shortcuts rows, with region.
        cells: The quality_cells rows, with region.
        entries: The quality_entries rows: one per region and entry.
        regions: The quality_regions rows.
        classes: The quality_classes rows.
        stats: judge's columns of quality_stats.
    """

    rivals: list[dict[str, Any]]
    shortcuts: list[dict[str, Any]]
    cells: list[dict[str, Any]]
    entries: list[dict[str, Any]]
    regions: list[dict[str, Any]]
    classes: list[dict[str, Any]]
    stats: dict[str, Any]


def judge(
    cells: list[dict[str, Any]],
    rivals: list[dict[str, Any]],
    shortcuts: list[dict[str, Any]],
    branches: pl.DataFrame,
    classes: list[str],
    columns: list[str],
    tau: float,
    confidence: float,
) -> Verdicts:
    """Return the verdicts of quality_report at tau and the confidence.

    With alpha = q = 1 - confidence. The counts of every cell are read
    on two sets of its rows (src.quality.Counts): half A, and the rows
    that judge, outside A (the rows of B for the SEARCHED entries, every
    row outside A for the FACTS: <fact>_all - <fact>_a of all_rows -
    rows_a); both are summed up each class's cut (src.quality.node_sums).
    A class is cut when its cells have rows of A.

    In a cut class of k nodes:
    - the verdicts of A of every node (src.quality.node_verdicts) at
      alpha / k, with their counts, build the regions
      (src.cells.merge_nodes at alpha / k);
    - the verdicts of A of every region at alpha screen its yes: an
      entry on which A says no cannot be yes.
    A class not cut is one region (its one cell) with no rows of A: its
    entries are judged on all its rows, none screened, and
    single_feature_cut tests its column of the least p-value against
    the number of columns (Bonferroni, src.quality.entry_test).

    Every entry of every region (src.quality.entries) is then tested on
    the rows that judge (src.quality.entry_counts, entry_test;
    single_feature_cut on the column of the most rows of A). Over every
    region of the dataset the p-values are corrected by Benjamini and
    Hochberg (src.quality.false_discovery), in two families: the yes
    family, the entries A does not say no to, and the no family, every
    entry; an entry with no row that judges is in neither. An entry is
    yes when in the yes family with a corrected p_yes at most q, no when
    its corrected p_no is at most q, undecided otherwise. A region has a
    defect when an entry of it is yes; majority_overlap only against a
    class it has no minority_overlap against. The share of the CSV rows
    with a defect is that of all the rows (all_read) of the regions with
    it, per class and over the dataset.

    Args:
        cells: The tau-free quality_cells rows, sorted by cell, one per
            cell 0 to m - 1: cell, class, COUNTS, n_duplicates (the CSV
            rows of the cell that repeat a row: all_read - all_rows),
            conflict_with and the provenance columns of the cell
            (<key>_same, <key>_own, <key>_chance, <key>_n, time_near,
            time_near_own, time_n, flow_copies, flow_n; none without a
            provenance).
        rivals: The tau-free quality_rivals rows, one per cell and
            rival class with a row confused or tied: cell, class,
            rival_class, rival_cells (JSON list), confused_a, tied_a,
            confused_b and tied_b (its rows of A and of B confused and
            tied with the rival class).
        shortcuts: The tau-free quality_shortcuts rows, one per cell,
            rival class and column: cell, class, rival_class, column,
            rows_a and rows_b (its rows of A and of B whose distance to
            their nearest row of the rival class the column carries)
            and distance (the sum of the parts of those distances the
            column carries, over its rows read: evidence, read by no
            verdict).
        branches: The quality_branches rows, the cells' tree: node,
            class (the code), parent (-1 for a root), cell (null for a
            node that is not a cell), sorted by node, in pre-order per
            class.
        classes: The class names, by code.
        columns: The original columns of the points, in the order of
            src.quality.dominant_columns: the columns a shortcut can be
            on.
        tau: The threshold, in (0, 0.5].
        confidence: The level, in (0.5, 1).

    Returns:
        The Verdicts:
        - rivals, shortcuts and cells as given, with region (and
          rival_regions);
        - entries, one row per region and entry: region, class, defect,
          rival_class, column (of single_feature_cut's yes), x_a and n_a
          (on A; 0 in a class not cut), x_judged and n_judged (on the
          rows that judge), share, low and high (src.quality.
          share_interval of them), share_all (of every row, for a FACT:
          a fact, not an estimate, as it holds the rows of A that chose
          the region), p_yes, p_no, p_yes_adj and p_no_adj (corrected;
          null out of a family), in_yes_family, verdict_a (on A at
          alpha; null in a class not cut), verdict_test (on the rows that
          judge at alpha, before the correction) and verdict ("yes",
          "no" or "undecided");
        - regions, one row per region: region, class, n_cells, the sums
          of its cells, n_duplicates, copies_share (n_duplicates /
          all_read: the share of its CSV rows that repeat a row, a fact
          with no verdict), conflict_with, per FACT <defect>_share,
          _low, _high (on the rows that judge) and _all (of every row);
          rival_class with rival_share, _low and _high (the class of the
          most rows of A confused with it, of the rows that judge in a
          class not cut, its share on the rows that judge),
          minority_overlap_with, majority_overlap_with and
          single_feature_cut_with (the classes it has each against),
          cut_class, cut_share, cut_low, cut_high and cut_columns (the
          strongest shortcut, chosen the same way) and defects and
          undecided joined by ",", the provenance sums;
        - classes: class, cut, n_rows, n_read, rows_a, rows_b,
          all_rows, all_read, n_cells, n_regions, share_<defect>,
          share_no_defect;
        - stats: tau, confidence, alpha, q, n_regions, n_uncut (the
          classes not cut), n_entries, yes_family and no_family (their
          sizes), yes_a (the entries yes on A at alpha in the yes
          family) and yes_a_lost (of them, those not yes in the end),
          demoted (the entries decided at alpha on the rows that judge
          and undecided after the correction), entries_<defect> (the
          yes entries of each defect), regions_<defect> (the regions
          with it, after majority_overlap yields), regions_no_defect,
          undecided_<defect>, share_<defect> and share_no_defect.
    """
    alpha = level = 1.0 - confidence
    code = {name: k for k, name in enumerate(classes)}
    nodes = branches["node"].to_list()
    at = {v: i for i, v in enumerate(nodes)}
    parent = np.array([at.get(p, -1) for p in branches["parent"].to_list()])
    node_cell = branches["cell"].fill_null(-1).to_numpy().astype(np.int64)
    node_class = branches["class"].to_numpy().astype(np.int64)
    m = len(cells)

    def summed(key: str) -> np.ndarray:
        values = np.array([c.get(key) or 0 for c in cells], dtype=np.float64)
        return node_sums(parent, node_cell, values)

    count = {key: summed(key) for key in COUNTS}
    extra = [key for key in (cells[0] if cells else {}) if key not in _MEASURED]
    origin = {key: summed(key) for key in extra}  # the provenance sums
    cell_a, cell_j = cell_counts(cells, rivals, shortcuts, code, columns)
    node_a = _summed(cell_a, parent, node_cell)
    node_j = _summed(cell_j, parent, node_cell)
    conflict = _node_sets(
        parent, node_cell, [set(_listed(c["conflict_with"])) for c in cells]
    )
    region = np.empty(m, dtype=np.int64)  # per cell, the top node of its region
    records: list[dict[str, Any]] = []
    chosen: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # per top, A or judged
    cut: dict[str, bool] = {}
    for own in dict.fromkeys(node_class.tolist()):  # the classes in tree order
        span = np.flatnonzero(node_class == own)
        first = int(span[0])
        mine = node_cell[span]
        base = int(mine[mine >= 0].min())
        cut[classes[own]] = bool(node_a.rows[first] > 0)
        if cut[classes[own]]:
            tree = CellTree(
                parent=np.where(parent[span] >= 0, parent[span] - first, -1),
                cell=np.where(mine >= 0, mine - base, -1),
            )
            found = _regions(tree, _take(node_a, span), own, tau, alpha / len(span))
            region[base : base + len(found)] = found + first
            tops = np.unique(found) + first
        else:  # one cell, one region, judged on all its rows
            region[base] = first
            tops = np.array([first])
        a, j = _take(node_a, tops), _take(node_j, tops)
        screen = node_verdicts(a, own, tau, alpha) if cut[classes[own]] else None
        for i, t in enumerate(tops.tolist()):
            source = a if cut[classes[own]] else j
            chosen[t] = (source.confused[i], source.shortcut[i])
        for defect, target, threshold in entries(own, len(classes), tau):
            x_j, n_j = entry_counts(j, defect, target)
            x_a, n_a = entry_counts(a, defect, target)
            column = None
            if x_j.ndim == 2 and cut[classes[own]]:
                column = x_a.argmax(axis=1)  # chosen on A, judged outside it
            p_yes, p_no, column = entry_test(x_j, n_j, threshold, column)
            if x_j.ndim == 2:
                g = np.arange(len(tops))
                x_j, x_a = x_j[g, column], x_a[g, column]
            share, low, high = share_interval(x_j, n_j, confidence)
            share, low, high = (np.atleast_1d(v) for v in (share, low, high))
            for i, t in enumerate(tops.tolist()):
                every = None
                if defect in FACTS:
                    rows = count["all_rows"][t]
                    every = count[f"{FACTS[defect]}_all"][t] / rows if rows else None
                records.append(
                    {
                        "top": t,
                        "region": int(nodes[t]),
                        "class": classes[own],
                        "defect": defect,
                        "rival_class": None if target is None else classes[target],
                        "target": target,
                        "column": columns[column[i]] if column[i] >= 0 else None,
                        "x_a": int(round(float(x_a[i]))),
                        "n_a": int(round(float(n_a[i]))),
                        "x_judged": int(round(float(x_j[i]))),
                        "n_judged": int(round(float(n_j[i]))),
                        "share": _number(share[i]),
                        "low": float(low[i]),
                        "high": float(high[i]),
                        "share_all": every,
                        "p_yes": float(p_yes[i]),
                        "p_no": float(p_no[i]),
                        "verdict_a": (
                            None if screen is None else screen[i][(defect, target)]
                        ),
                    }
                )
    decide(records, level)
    of_top: dict[int, list[dict[str, Any]]] = {}
    for r in records:
        of_top.setdefault(r["top"], []).append(r)
    regions = []
    for t, mine in of_top.items():
        found = {(r["defect"], r["target"]): r["final"] for r in mine}
        own = held(found)
        row: dict[str, Any] = {
            "region": int(nodes[t]),
            "class": classes[node_class[t]],
            "n_cells": int((region == t).sum()),
            **{
                key: (
                    float(count[key][t])
                    if key.endswith("_read")
                    else int(count[key][t])
                )
                for key in COUNTS
            },
        }
        copies = float(count["all_read"][t] - count["all_rows"][t])
        row["n_duplicates"] = copies
        row["copies_share"] = copies / row["all_read"] if row["all_read"] else None
        row["conflict_with"] = _names(conflict[t], classes)
        for r in mine:
            if r["defect"] in FACTS:
                d = r["defect"]
                row.update(
                    {
                        f"{d}_share": r["share"],
                        f"{d}_low": r["low"],
                        f"{d}_high": r["high"],
                        f"{d}_all": r["share_all"],
                    }
                )
        read = float(node_j.read[t])
        picked, cuts = chosen[t]
        row.update(_worst_rival(picked, node_j.confused[t], read, classes, confidence))
        row.update(
            minority_overlap_with=_names(own["minority_overlap"], classes),
            majority_overlap_with=_names(own["majority_overlap"], classes),
            single_feature_cut_with=_names(own["single_feature_cut"], classes),
            **_strongest(cuts, node_j.shortcut[t], read, columns, classes, confidence),
        )
        defects = [d for d in DEFECTS if own[d]]
        undecided = [
            d
            for d in DEFECTS
            if d not in defects
            and any(v is None for (e, _), v in found.items() if e == d)
        ]
        row["defects"] = ",".join(defects) or None
        row["undecided"] = ",".join(undecided) or None
        for key in extra:
            value = origin[key][t]
            row[key] = int(value) if key.endswith("_n") else float(value)
        regions.append(row)
    cell_rows = [
        {"cell": c["cell"], "region": int(nodes[region[c["cell"]]]), **_without(c)}
        for c in cells
    ]
    rival_rows = [_rival_row(r, region, nodes) for r in rivals]
    shortcut_rows = [
        {"cell": r["cell"], "region": int(nodes[region[r["cell"]]]), **_without(r)}
        for r in shortcuts
    ]
    class_rows = _class_rows(cell_rows, regions, classes, cut)
    entry_rows = [
        {key: r[key] for key in _ENTRY}
        | {
            "verdict_a": _word(r["verdict_a"]) if cut[r["class"]] else None,
            "verdict_test": _word(r["verdict_test"]),
            "verdict": _word(r["final"]),
        }
        for r in records
    ]
    stats = {
        "tau": tau,
        "confidence": confidence,
        "alpha": round(alpha, 12),  # 1 - confidence without the residue of floats
        "q": round(level, 12),
        "n_regions": len(regions),
        "n_uncut": sum(not v for v in cut.values()),
        "n_entries": len(records),
        "yes_family": sum(r["in_yes_family"] for r in records),
        "no_family": sum(r["p_no_adj"] is not None for r in records),
        "yes_a": sum(r["verdict_a"] is True and r["in_yes_family"] for r in records),
        "yes_a_lost": sum(
            r["verdict_a"] is True and r["in_yes_family"] and r["final"] is not True
            for r in records
        ),
        "demoted": sum(
            r["verdict_test"] is not None and r["final"] is None for r in records
        ),
        **{
            f"entries_{d}": sum(
                r["defect"] == d and r["final"] is True for r in records
            )
            for d in DEFECTS
        },
        **{
            f"regions_{d}": sum(d in _listed(r["defects"]) for r in regions)
            for d in DEFECTS
        },
        "regions_no_defect": sum(not r["defects"] for r in regions),
        **{
            f"undecided_{d}": sum(d in _listed(r["undecided"]) for r in regions)
            for d in DEFECTS
        },
        **_shares(regions),
    }
    return Verdicts(
        rival_rows, shortcut_rows, cell_rows, entry_rows, regions, class_rows, stats
    )


def _worst_rival(
    chosen: np.ndarray,
    confused: np.ndarray,
    read: float,
    classes: list[str],
    confidence: float,
) -> dict[str, Any]:
    """Return rival_class, rival_share, rival_share_low and rival_share_high of a region.

    Args:
        chosen: Per class, the region's rows confused with it on the
            rows that choose the rival class (A, or the rows that judge
            in a class not cut), shape (classes,): the rival class is
            that of the most (ties to the lower code).
        confused: Per class, its rows that judge confused with it, shape
            (classes,).
        read: Its rows that judge (of B), the rows of the share.
        classes: The class names, by code.
        confidence: The level of the bounds (src.quality.share_interval).

    Returns:
        The four values; nulls when no row of chosen is confused.
    """
    if not (chosen > 0).any():
        return dict.fromkeys(_RIVAL)
    k = int(np.argmax(chosen))
    share, low, high = share_interval(confused[k], read, confidence)
    return dict(zip(_RIVAL, (classes[k], _number(share), float(low), float(high))))


_RIVAL = ("rival_class", "rival_share", "rival_share_low", "rival_share_high")


def _strongest(
    chosen: np.ndarray,
    shortcut: np.ndarray,
    read: float,
    columns: list[str],
    classes: list[str],
    confidence: float,
) -> dict[str, Any]:
    """Return cut_class, cut_share, cut_low, cut_high and cut_columns of a region's strongest shortcut.

    Args:
        chosen: Per class and column, the region's rows set apart from
            their nearest row of the class by the column, on the rows
            that choose (A, or the rows that judge in a class not cut),
            shape (classes, columns): the shortcut is the class and
            column of the most (ties to the lower class code, then
            column).
        shortcut: The same of its rows that judge, shape (classes,
            columns).
        read: Its rows that judge (of B), the rows of the shares.
        columns: The original columns, by index.
        classes: The class names, by code.
        confidence: The level of the bounds (src.quality.share_interval).

    Returns:
        The class, the share of the rows that judge on its column and
        its bounds, and cut_columns: JSON list of [column, share] of the
        rows that judge, for the columns of that class with a row, the
        highest first. Nulls when no row of chosen is set apart.
    """
    if not (chosen > 0).any():
        return dict.fromkeys(_CUT)
    k, j = np.unravel_index(int(np.argmax(chosen)), chosen.shape)
    share, low, high = share_interval(shortcut[k, j], read, confidence)
    listed = [
        [columns[c], float(shortcut[k, c] / read)]
        for c in np.argsort(-shortcut[k], kind="stable")
        if read > 0 and shortcut[k, c] > 0
    ]
    found = (classes[k], _number(share), float(low), float(high), json.dumps(listed))
    return dict(zip(_CUT, found))


_CUT = ("cut_class", "cut_share", "cut_low", "cut_high", "cut_columns")


def cell_counts(
    cells: list[dict[str, Any]],
    rivals: list[dict[str, Any]],
    shortcuts: list[dict[str, Any]],
    code: dict[str, int],
    columns: list[str],
) -> tuple[Counts, Counts]:
    """Return the counts of every cell on its rows of A, and on its rows that judge (outside A).

    Args:
        cells: The quality_cells rows, one per cell 0 to m - 1, in that
            order (judge's).
        rivals: The quality_rivals rows (judge's).
        shortcuts: The quality_shortcuts rows (judge's).
        code: The class code of every class name.
        columns: The original columns, by index (judge's).

    Returns:
        The counts of every cell, shape (m, ...): on A (rows and read
        both rows_a), and on the rows that judge (rows: all_rows -
        rows_a; read: rows_b; a fact: <fact>_all - <fact>_a). A count
        absent from a row is 0.
    """
    m, n_classes = len(cells), len(code)

    def column(key: str) -> np.ndarray:
        return np.array([c.get(key) or 0 for c in cells], dtype=np.float64)

    rows_a = column("rows_a")
    fact = {f: (column(f"{f}_a"), column(f"{f}_all")) for f in FACTS.values()}
    confused = np.zeros((2, m, n_classes))
    for r in rivals:
        k = code[r["rival_class"]]
        confused[0, r["cell"], k] += r["confused_a"]
        confused[1, r["cell"], k] += r["confused_b"]
    index = {name: j for j, name in enumerate(columns)}
    shortcut = np.zeros((2, m, n_classes, len(columns)))
    for r in shortcuts:
        k, j = code[r["rival_class"]], index[r["column"]]
        shortcut[0, r["cell"], k, j] += r["rows_a"]
        shortcut[1, r["cell"], k, j] += r["rows_b"]
    on_a = Counts(
        rows=rows_a,
        read=rows_a,
        **{f: fact[f][0] for f in FACTS.values()},
        confused=confused[0],
        shortcut=shortcut[0],
    )
    judging = Counts(
        rows=column("all_rows") - rows_a,
        read=column("rows_b"),
        **{f: fact[f][1] - fact[f][0] for f in FACTS.values()},
        confused=confused[1],
        shortcut=shortcut[1],
    )
    return on_a, judging


def _summed(counts: Counts, parent: np.ndarray, node_cell: np.ndarray) -> Counts:
    """Return the counts of every node of the cuts: those of its cells summed (src.quality.node_sums)."""
    return Counts(
        **{
            f.name: node_sums(parent, node_cell, getattr(counts, f.name))
            for f in fields(Counts)
        }
    )


def _take(counts: Counts, at: np.ndarray) -> Counts:
    """Return the counts of the groups at positions at."""
    return Counts(**{f.name: getattr(counts, f.name)[at] for f in fields(Counts)})


def _regions(
    tree: CellTree, counts: Counts, own: int, tau: float, alpha: float
) -> np.ndarray:
    """Return the top node of the region of every cell of a cut class: src.cells.merge_nodes on the verdicts of A at alpha.

    Args:
        tree: The cut of the class.
        counts: The counts of A of its nodes, in the order of the cut.
        own: The class code.
        tau: The threshold.
        alpha: The level of the verdicts and of the test between
            siblings: 1 - confidence over the nodes of the cut.

    Returns:
        Per cell of the class (from 0), the index in the cut of its
        region's top node.
    """
    verdicts = node_verdicts(counts, own, tau, alpha)
    found: list[dict] = [{} for _ in range(len(tree.parent))]
    for defect, target, _ in entries(own, counts.confused.shape[1], tau):
        x, n = entry_counts(counts, defect, target)
        for v, place in enumerate(found):
            place[(defect, target)] = (x[v], float(n[v]))
    return merge_nodes(tree, verdicts, found, alpha)


def decide(records: list[dict[str, Any]], level: float) -> None:
    """Add to every record verdict_test, in_yes_family, p_yes_adj, p_no_adj and final.

    verdict_test is the verdict at level on the rows that judge, before
    any correction. The p-values are corrected by Benjamini and Hochberg
    (src.quality.false_discovery) over every record of the dataset, in
    two families: the yes family, the records with a row that judges on
    which A does not say no (verdict_a not False), and the no family,
    every record with a row that judges. final is True when in the yes
    family with a corrected p_yes at most level, False when the
    corrected p_no is, None (undecided) otherwise.

    Args:
        records: One per entry of every group judged together: p_yes,
            p_no and n_judged (on the rows that judge), verdict_a (True,
            False or None; None where there is no A). Changed in place.
        level: alpha and q, 1 - confidence.
    """
    p_yes = np.array([r["p_yes"] for r in records], dtype=np.float64)
    p_no = np.array([r["p_no"] for r in records], dtype=np.float64)
    some = np.array([r["n_judged"] > 0 for r in records], dtype=bool)
    family = some & np.array([r["verdict_a"] is not False for r in records], dtype=bool)
    yes_adj, no_adj = np.full(len(records), np.nan), np.full(len(records), np.nan)
    yes_adj[family] = false_discovery(p_yes[family])
    no_adj[some] = false_discovery(p_no[some])
    for i, r in enumerate(records):
        r["verdict_test"] = verdict(r["p_yes"], r["p_no"], level)
        r["in_yes_family"] = bool(family[i])
        r["p_yes_adj"] = float(yes_adj[i]) if family[i] else None
        r["p_no_adj"] = float(no_adj[i]) if some[i] else None
        yes = bool(family[i] and yes_adj[i] <= level)
        no = bool(some[i] and no_adj[i] <= level and not yes)
        r["final"] = True if yes else False if no else None


_ENTRY = ("region", "class", "defect", "rival_class", "column", "x_a", "n_a")
_ENTRY += ("x_judged", "n_judged", "share", "low", "high", "share_all")
_ENTRY += ("p_yes", "p_no", "p_yes_adj", "p_no_adj", "in_yes_family")
# the columns of a quality_entries row before its verdicts


def _word(value: bool | None) -> str:
    """Return a verdict as the word the tables log: yes, no or undecided."""
    return {True: "yes", False: "no", None: "undecided"}[value]


def _number(value: Any) -> float | None:
    """Return a float, None for nan (a share of no rows)."""
    value = float(value)
    return None if np.isnan(value) else value


_MEASURED = ("cell", "region", "class", *COUNTS, "n_duplicates", "conflict_with")
# the columns of a quality_cells row that are no provenance sum


def held(found: dict) -> dict[str, set]:
    """Return, per defect, the targets an entry has it against: majority_overlap not where minority_overlap.

    Args:
        found: The final verdicts of one group (a region), by (defect,
            target): True, False or None; target a class code, None for
            a defect against no class.

    Returns:
        Per defect of DEFECTS, the targets of its entries with a yes
        (None for a defect against no class); empty for none.
    """
    out: dict[str, set] = {d: set() for d in DEFECTS}
    for (d, target), value in found.items():
        if value is not True:
            continue
        if d == "majority_overlap" and found.get(("minority_overlap", target)) is True:
            continue
        out[d].add(target)
    return out


def _node_sets(
    parent: np.ndarray, node_cell: np.ndarray, per_cell: list[set]
) -> list[set]:
    """Return, per node, the union of the sets of the cells below it."""
    out: list[set] = [set() for _ in range(len(parent))]
    for v in range(len(parent) - 1, -1, -1):  # children after their parent
        if node_cell[v] >= 0:
            out[v] |= per_cell[node_cell[v]]
        if parent[v] >= 0:
            out[parent[v]] |= out[v]
    return out


def _class_rows(
    cell_rows: list[dict], regions: list[dict], classes: list[str], cut: dict[str, bool]
) -> list[dict]:
    """Return the quality_classes rows: per class whether it is cut, its counts and _shares over its regions."""
    rows = []
    for name in classes:
        own = [r for r in cell_rows if r["class"] == name]
        if not own:
            continue
        mine = [r for r in regions if r["class"] == name]
        rows.append(
            {
                "class": name,
                "cut": cut[name],
                **{key: sum(r[key] for r in own) for key in _CLASS_COUNTS},
                "n_cells": len(own),
                "n_regions": len(mine),
                **_shares(mine),
            }
        )
    return rows


_CLASS_COUNTS = ("n_rows", "n_read", "rows_a", "rows_b", "all_rows", "all_read")


def _shares(regions: list[dict]) -> dict[str, float]:
    """Return share_<defect> and share_no_defect: the share of all the CSV rows of these regions in regions with it, or with none."""
    total = sum(r["all_read"] for r in regions)

    def share(rows: float) -> float:
        return rows / total if total else 0.0

    return {
        **{
            f"share_{d}": share(
                sum(r["all_read"] for r in regions if d in _listed(r["defects"]))
            )
            for d in DEFECTS
        },
        "share_no_defect": share(
            sum(r["all_read"] for r in regions if not r["defects"])
        ),
    }


def _rival_row(rival: dict, region: np.ndarray, nodes: list) -> dict:
    """Return a quality_rivals row with the region of its cell, after the cell, and of its rival cells, after them."""
    row: dict[str, Any] = {}
    for key, value in rival.items():
        if key in ("region", "rival_regions"):
            continue
        row[key] = value
        if key == "cell":
            row["region"] = int(nodes[region[value]])
        if key == "rival_cells":
            others = json.loads(value)
            row["rival_regions"] = json.dumps(
                sorted({int(nodes[region[o]]) for o in others})
            )
    return row


def _without(row: dict) -> dict:
    """Return a quality_cells row without cell and region (they come first)."""
    return {k: v for k, v in row.items() if k not in ("cell", "region")}


def _names(codes, classes: list[str]) -> str | None:
    """Return the names of class codes (or names) in code order joined by ",", None for none."""
    ks = sorted(c if isinstance(c, int) else classes.index(c) for c in codes)
    return ",".join(classes[c] for c in ks) or None


def _listed(value: str | None) -> list[str]:
    return value.split(",") if value else []
