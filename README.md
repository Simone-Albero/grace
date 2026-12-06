# grace

grace finds the defects of a labelled tabular dataset (mostly network intrusion detection datasets) without training
any model. It cuts each class into a tree of small cells of nearby rows on half of its rows, merges the cells into
regions, the largest branches whose verdicts do not contradict each other, and judges every region for seven defects
(after the data design smells of Flood et al., EuroS&P 2024) on the other rows, with exact tests and a control of
false discoveries over the dataset. You read the report in a dashboard.

## Install

Python 3.12. Run every command from the repo root: the paths in the configs are relative to it.

```
python3.12 -m venv venv
venv/bin/pip install -r requirements.txt
```

## Run

```
make run DATA=cic_2018        # the four stages in order
make dashboard                # http://127.0.0.1:8000 (PORT=<n> to change it)
```

`DATA` is a name of `configs/datasets/` or the path of a yaml. `METHOD=<name|yaml>` picks another method
(default `configs/method/default.yaml`). One stage at a time:

```
python main.py --stage clean          --dataset cic_2018
python main.py --stage prepare        --dataset cic_2018
python main.py --stage cells          --dataset cic_2018
python main.py --stage quality_report --dataset cic_2018
```

Each stage reads what the one before it wrote. After you change a config or rerun a stage, rerun every stage after it.

## Add a dataset

1. Put the CSV under `resources/raw_data/` (not tracked by git).
2. Write `configs/datasets/<name>.yaml`:

```yaml
name: my_dataset
path: resources/raw_data/my_dataset/*.csv  # one file or a glob, read as one dataset
label_col: Label
num_cols: [Flow Duration, Total Fwd Packet]  # numeric features
cat_cols: [Dst Port, Protocol]               # categorical features
top_n: 32                 # categorical values with their own one-hot slot; the rest share one
seed: 42
output_dir: resources/processed/my_dataset
db_path: resources/processed/grace.db

significant_digits: 10    # optional: round every number to 10 significant digits as it is read, so that files
                          #   writing the same value with more or fewer digits give the same row

provenance:               # optional: where each row comes from (never features, except dst_port)
  src_ip: Src IP          # a column missing from a file is read as null there
  src_port: Src Port
  dst_ip: Dst IP
  dst_port: Dst Port
  time: Timestamp
  time_format: "%Y-%m-%d %H:%M:%S%.f"  # or a list of formats, tried in order, for files that differ
  time_afternoon_before: 8  # optional: times on 12 hours without AM/PM; an hour under 8 gets 12 hours
```

3. `make run DATA=my_dataset`.

The yamls in `configs/datasets/` are further examples.

## Method parameters

`configs/method/default.yaml`, shared by every dataset:

| key | default | meaning |
|---|---|---|
| `quality.tau` | 0.1 | the one threshold of the report (see the table below) |
| `quality.confidence` | 0.95 | level of the report: every share is tested at alpha = 1 − confidence, and the expected share of false verdicts over the dataset is at most 1 − confidence |
| `quality.power` | 0.5 | power asked of a test on the rows of a cell at a share tau past its threshold; it sizes the cells |
| `quality.near_copy_digits` | 3 | significant digits two rows of a class are compared at as near copies (`low_variability`) |
| `cells.max_sample_rows` | 10000 | most distinct rows of a class the method reads (a bound of computation); `null` reads every row, else at least 4 · `min_rows` |

`min_rows`, the fewest rows of a cell, is no key: it is the fewest rows on which the exact test of a share reaches
`power` at a share tau past tau or one half, on every size a cell can have (85 at the defaults). tau, the confidence
and the power so set the size of the cells: another value means running `cells` and `quality_report` again. The
dashboard shows the verdicts of the run.

The one approximation: each class is read on a uniform sample of at most `max_sample_rows` of its distinct rows, the
first of one random order of the class (a larger value reads the same rows and more). Every property of a row read
(its nearest rows, the rows equal to it, its copies) is searched among all the rows. In a class read on a sample, a
defect touching fewer than about `min_rows` of the rows that build its structure is not seen.

## How it works

| stage | what it does | writes |
|---|---|---|
| `clean` | reads the CSVs twice in streaming (without the header lines a file repeats and its blank lines; a byte that is not UTF-8 is read as U+FFFD), keeps one copy of each row and counts its copies, finds the rows equal under two labels, drops constant columns | `data.parquet`, `provenance.parquet`, `conflicts.parquet` |
| `prepare` | numbers to sign(x)·log1p(\|x\|), then standardized; categoricals to weighted one-hot | `points.npy` (float32), `points.json` |
| `cells` | samples each class in two halves, builds its Ward tree on half A, splits while a node holds at least twice the cell size; every other row joins the cell of its nearest row of A | `cells.parquet`, `assignments.parquet`, `cell_tree.parquet` |
| `quality_report` | finds the nearest row of every class of every row read among all the rows, reads the facts of every row in one pass, counts every cell on its rows of A, of B and on all its rows, merges the cells into regions on A and judges them outside A | `rivals.parquet`, tables in the DB |

**The rows that choose a region never judge it.** The rows read of a class are split in two halves, the even and the
odd positions of its random order: half A builds the tree, the cells and the regions; the other rows judge them. A
class with fewer than 4 · `min_rows` rows read is not cut: it is one region, judged on all its rows. What a verdict
estimates is a propensity: the probability that a row of the class falling in the region has the property (the rows
of a class are taken as exchangeable draws, the rows of the other classes as fixed).

A row is confused with a class k when its nearest row of k is nearer than its nearest row of its own class; a row as
near to both is tied, and not confused (the tied rows are logged as evidence and decide no verdict). Every share is
tested against its threshold by two one-sided exact binomial tests: the region has a defect (yes), has it not (no),
or is undecided. The p-values of every region of the dataset are corrected by Benjamini and Hochberg in two families:
the yes family (the entries on which half A does not say no) and the no family (every entry).

Regions: the verdicts of A, at alpha divided by the nodes of the class's tree, decide the merge. A branch merges its
two children when no entry has both a yes and a no in it (for `single_feature_cut`, a yes on two columns counts as a
contradiction), and when a child alone is yes on an entry, the two children's shares do not differ by Fisher's exact
test. An undecided verdict never stops a merge. A region is the highest branch merged; its verdicts are read on its
rows outside A.

Provenance, when the dataset names it, supports a verdict and never decides one: for each key and for the time, how
often a row shares it with its nearest row of another class, against its nearest row of its own class (the control)
and chance, the hosts of each region, and how many of its copies are the same flow written again (equal on every
provenance column too) rather than distinct flows that look alike (a flood, a scan).

## Defects

Each defect is the share of a region's distinct rows with a property. The structural defects and `low_variability`
are facts every row has: a region judges them on all its rows outside A. The overlaps and `single_feature_cut` are
known for the rows read only (their nearest rows are searched): a region judges them on its rows of B.

| family | defect | a region has it when | why it matters |
|---|---|---|---|
| structural | `invalid_values` | at least tau of its rows hold an empty, unparsable, NaN or infinite value | by definition |
| structural | `duplicates` | at least tau of its rows have a copy in the CSV | copies can fall on both sides of a train/test split |
| structural | `label_conflict` | at least tau of its rows equal a row of another class on every feature | no classifier can tell them apart |
| overlap | `minority_overlap` | at least one half of its rows are confused with a class | its class is the minority where it lies: wrong labels, or a true minority |
| overlap | `majority_overlap` | at least tau of its rows are confused with a class, and it has no `minority_overlap` against it | part of it is mixed with the other class |
| generalization | `single_feature_cut` | against a class, at least one half of its rows are set apart from their nearest row of that class by one column, the same for them all: that column carries at least half of their squared distance to it | a model can tell the two classes by that column there (it need not: other columns may tell them too): an artefact or a legitimate signal |
| generalization | `low_variability` | at least tau of its rows have a near copy in their class: a row equal to them once numbers are rounded to `near_copy_digits` significant digits | little variety at the precision of the data: a model sees almost the same rows in training and test |

Next to `duplicates`, a region reports `copies_share`, the share of its CSV rows that repeat a row: a fact with no
verdict. For the facts every row has, it also reports the share of all its rows (`<defect>_all`): a fact, not an
estimate, as it holds the rows of A that chose the region.

The names describe the geometry, not the cause: whether a `minority_overlap` is a wrong label or a true minority,
whether a cut is an artefact, the provenance and the domain say.

## Results

The dashboard (`make dashboard`) has three tabs for the datasets of `configs/datasets/`. The quality tab shows per
class the share of rows with each defect, and per region the evidence of each defect and every entry as it was tested
(the counts on half A and on the rows that judge, the share with its interval, the p-values before and after the
correction, the verdicts); in this tab a "cell" is a region. The cells tab shows the tree of each class and a map of
its leaves (the stage's cells), sized in rows of A; a class not cut is marked. The data
tab shows what clean and prepare kept and dropped. Each tab shows the latest successful run and the parameters it
used.

The parquet files of each dataset are in its `output_dir`. A row's position in `data.parquet` is its id in every other
file.

The database is one SQLite file (`db_path`) holding every run. `runs` lists every stage run with its config and
status. The counts are in `quality_cells` (per cell, on its rows of A and on all its rows), `quality_rivals` (per cell
and rival class, per half), `quality_shortcuts` (per cell, rival class and column, per half) and `quality_branches`
(the tree); the verdicts in `quality_entries` (one row per region and entry: the counts on A and on the rows that
judge, the share with its interval, the p-values before and after the correction, the verdicts),
`quality_regions`, `quality_classes` and `quality_stats` (the whole dataset). Every table carries a `run_id`.

## Extending

- A measure: a function in `src/quality.py`, called in `stages/quality_report.py`. A count of a cell goes in
  `quality_cells`, on the rows of A and on the rows that judge, and `src/report.judge` sums it up the tree; one by
  rival class and column, as the shortcuts of `single_feature_cut`, in a table of its own (`quality_shortcuts`, which
  also holds, as evidence read by no verdict, the part of the distance to the rival class every column carries:
  `distance`, ranking the columns of a region by what sets it apart from that class). A measure must not depend on
  tau or the confidence: they are applied in `src/report.judge`, and enter the counts only through the size of the
  cells.
- A defect: its name in a family of `src/quality.py` (`DEFECTS`), its count in `Counts` and `entry_counts`, its
  threshold in `entries`, its columns in the region rows of `src/report.judge`, and a line in the table above.

## Limits

- A rerun overwrites the files of its stage, and nothing records which run wrote a stage's inputs.
- Two method yamls on the same dataset share its `output_dir`.
- A run killed by anything but Ctrl-C stays `running` in the DB.
- The nearest-row search is exact and brute force, on every core: its time grows with the rows read times all the
  rows.
- Every test treats a region's rows that judge as independent draws; rows of one burst of a flow are not quite, so
  the margins are a little optimistic. The correction of Benjamini and Hochberg holds on the entries (region, defect,
  rival class), not on the defects reported after `majority_overlap` yields to `minority_overlap`.
- Half the rows read build the structure and half judge it: a region is judged on fewer rows than it holds.
  `minority_overlap` is found reliably only well over one half (at the default power, a true share of 0.6 is seldom
  declared); `majority_overlap` flags the same regions.
- The merge reads the verdicts of A at alpha over the nodes of the tree: a true but weak difference between two
  children does not set them apart. A pile of equal rows is never split: a defect smaller than the pile is not seen.
- `single_feature_cut` weighs a column by its part of the distance, so it depends on the representation (the log,
  the standardisation, the weight of a one-hot column): a column of few values far apart, once standardised, carries
  the distance more easily. It says where a model can tell two classes by one column, not that a model does.
- `low_variability` is a lower bound (two values on either side of a rounding edge do not match), and it falls with
  the number of columns: it does not compare across datasets.
- `cic_2018_broken`: the IPs are in one file only, and the times are on 12 hours, read with `time_afternoon_before`
  (the rows at 20:xx local read as 08:xx).
