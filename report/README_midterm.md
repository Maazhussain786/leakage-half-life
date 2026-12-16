# Image module: data leakage auditing on CORe50 (classical ML only)

Part of the CS-245 project *Dataset Quality Analyzer*. This module asks whether
classical ML can find near-duplicate images across train/test partitions, and how
keeping related images together changes classification accuracy.

No neural-network library is used or installed: features are fixed formulas
(pHash, dHash, HOG, HSV histogram, SSIM) and models are scikit-learn.

## Setup

```
cd image_module
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
```

## Data

CORe50 128x128 (Lomonaco & Maltoni, 2017): 50 objects in 10 categories
(category = (object_id - 1) // 5), 11 sessions, 20 fps clips. We use sessions
1, 4, 7, 10 and every 10th frame of each clip by position: 6,000 frames,
30 per clip, 120 per object.

The official server streams the 5.9 GB `core50_128x128.zip` at about 20 KB/s per
connection, so the full download takes days. `scripts/fetch_core50_subset.py`
reads the zip's central directory with HTTP range requests and extracts only
the 6,000 needed members, checking each against the archive CRC32. The files
land in the same layout a full unzip produces (`data/raw/core50_128x128/sS/oO/`).
If the full archive is unzipped there instead, the pipeline works unchanged.

```
.venv/Scripts/python scripts/fetch_core50_subset.py        # ~7 min, ~212 MB
```

## Run everything from scratch

```
.venv/Scripts/python scripts/run_all.py
```

This deletes and regenerates `data/derived/`, `results/` and `figures/`, then runs:
originals and variants -> features -> detector fitting on train/val pairs ->
freeze (joblib + SHA256) -> one test evaluation -> auditor grouping -> split
comparison -> fixed-test control -> figure, results table and SHA256 manifest.
It takes about 5-6 minutes on an 18-core machine.

Report helpers: `scripts/make_report_table.py` prints the report table from the
CSVs, `scripts/check_report_numbers.py` lists any number in the report that is
not found in `results/` or `config.yaml`, and `scripts/word_count.py` counts
body words.

To check reproducibility, copy `results/manifest_sha256.csv` aside, rerun, then:

```
.venv/Scripts/python scripts/compare_manifests.py OLD_MANIFEST results/manifest_sha256.csv
```

`runtime_s` is wall-clock time and is the only field expected to change, so CSVs
with that column are compared with it dropped; all other files are compared byte
for byte.

## Outputs

| File | Content |
|---|---|
| `data/samples_originals.csv`, `data/samples_variants.csv` | sample tables |
| `results/detector_runs.csv` | frozen detectors on the test partition (run once) |
| `results/split_comparison_runs.csv` | random / reference_group / auditor_group x 2 classifiers x 3 seeds |
| `results/fixed_test_runs.csv` | clean / synthetic_leak / burst_leak x 2 classifiers x 3 seeds |
| `results/diagnostics/*.csv` | candidate recall, per-variant recall, ambiguous link rates, LR coefficients, grouping, summaries, split overlap |
| `results/models/*.joblib` | frozen detectors (SHA256 in `results/diagnostics/frozen_detectors.csv`) |
| `results/results_table.md` | the report table, generated from the CSVs |
| `figures/split_comparison.png` | the report figure |

Run CSV columns: `data_type, detector, classifier, split_type, seed, accuracy,
macro_f1, precision, recall, f1, average_precision, runtime_s`.

- Detector rows: pair-level accuracy and macro-F1 over the two pair classes;
  precision/recall/F1/AP for the duplicate class, on non-ambiguous test candidate
  pairs. `runtime_s` = fitting + threshold selection + test scoring (excluding
  per-image feature extraction).
- Classifier rows: precision/recall/F1 are macro-averaged (so `f1` equals
  `macro_f1`); `average_precision` is empty. `runtime_s` = fit + predict.

## Design notes

- Detector partitions are by object (3 train / 1 val / 1 test per category,
  seed 42); variants inherit their original's partition.
- Pair labels: 1 = same lineage, 0 = different object, ambiguous = same object
  but different lineage (excluded from detector training and metrics, reported
  separately).
- kNN candidates: HOG and the HSV histogram are each L2-normalised before
  concatenation (cosine distance), so the 1,764-d HOG block does not swamp the
  256-d colour block. Ties are broken by index so reruns are identical.
- LinearSVC uses `dual=True`: scikit-learn 1.7.2's `dual="auto"` picks the primal
  solver here, which did not converge in practical time on these features.
- IDs, labels, paths, sessions and frame numbers are never model inputs.
