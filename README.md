# leakage-half-life

**How far apart must video frames be before they stop leaking?**
Classical-ML leakage auditing on CORe50: synthetic copies vs natural near-duplicates.

> Part of the CS-245 (Machine Learning) term project *Dataset Quality Analyzer*, image module.

## The idea

Near-duplicate finders are usually tested on **edited copies** of an image (JPEG
compression, brightness change, flip, crop) because those come with exact ground truth.
In datasets built from video or photo bursts, the repeats that actually inflate test
scores are different: they are **neighbouring frames** of the same clip, taken
fractions of a second apart. This project asks:

1. **Transfer:** does a duplicate detector trained on edited copies catch natural neighbouring frames?
2. **Leakage half-life:** on a fixed test set, how fast does the accuracy boost from a leaked
   neighbour fade as the time gap between the two frames grows?
3. **Harm vs detection:** does the detector flag the pairs that actually inflate accuracy?

## Main results

Random forest, mean of 10 runs, on objects never seen in clean training. Only 150 of the 3,150
training frames change between rows (`results/halflife/rq2_rq3_summary.csv`).

| Leaked training frames | Accuracy | Gain over clean |
|---|---|---|
| none (clean) | 37.9% | - |
| easy edited copies | 97.7% | +59.9 points |
| hard edited copies | 74.7% | +36.9 points |
| same clip, 0.5 s away | 56.9% | +19.1 points |
| same clip, 10 s away | 48.8% | +10.9 points |
| same object, another session | 40.0% | +2.1 points |

The gain halves in about 0.59 s (95% CI 0.34-1.04) and levels off near 11 points. A pHash audit
removes the easy-copy gain (+0.3 left) but not the 0.5 s gain (+19.6 left).

## Constraints

Purely classical machine learning. No neural-network library is used or installed, not even
for features: every feature is a fixed formula (pHash, dHash, HOG, HSV histogram, SSIM) and
every model comes from scikit-learn.

## Setup

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt       # Linux / macOS
```

## Data

CORe50 128x128 (Lomonaco & Maltoni, 2017): 50 hand-held objects in 10 categories
(category = (object_id - 1) // 5), 11 sessions, 20 fps clips. We use sessions 1, 4, 7 and 10
and every 10th frame of each clip by position: 6,000 frames, 30 per clip, 120 per object.

The official server streams the 5.9 GB `core50_128x128.zip` at about 20 KB/s per connection.
`scripts/fetch_core50_subset.py` reads the zip's central directory with HTTP range requests
and extracts only the needed members, checking each against the archive CRC32. Files land in
the same layout a full unzip produces (`data/raw/core50_128x128/sS/oO/`).

```
.venv/Scripts/python scripts/fetch_core50_subset.py        # ~7 min, ~212 MB
```

The dataset itself is not redistributed in this repository.

## Layout

| Path | Content |
|---|---|
| `config.yaml` | every experiment setting (sessions, frame step, features, detector grid, seeds) |
| `src/config.py` | config loader and path helper |
| `src/data.py` | frame selection, object-level partitions, sample table |
| `src/variants.py` | controlled near-duplicate variants (easy and hard edits) |
| `src/features.py` | per-image features: pHash, dHash, HOG, HSV histogram, grey image |
| `src/pairs.py` | k-NN candidate retrieval, pair ground truth, six pair features |
| `src/detectors.py` | pHash-threshold baseline and logistic-regression pair detector |
| `src/transfer.py` | detectors trained on copies or on neighbouring frames, tested on both |
| `src/classify.py` | random forest, linear SVM and the split comparison |
| `src/halflife.py` | held-out objects, leaked blocks, accuracy and the half-life fit |
| `src/grouping.py` | object grouping from detected pairs (midterm) |
| `scripts/fetch_core50_subset.py` | range-request downloader for the CORe50 subset |
| `scripts/run_all.py` | midterm pipeline; **deletes and rebuilds** `data/derived`, `results` and `figures` |
| `scripts/run_halflife.py` | final experiments; run after `run_all.py`, writes `results/halflife/` |
| `scripts/make_*.py` | tables, figures and the pipeline diagram |
| `results/halflife/` | every number of the final experiments |
| `report/final_section/` | written report of the image module |
| `report/slides/` | presentation slides of the image module |
| `report/video/` | explainer videos and the scripts that make them |

![Pipeline](figures/pipeline_diagram.png)

## Design notes

- Detector partitions are by object (3 train / 1 val / 1 test per category); variants inherit
  their original's partition, so no pair crosses a partition.
- Pair labels: 1 = same lineage (a frame and its edited copies), 0 = different object,
  ambiguous = same object but different frame (kept out of detector training and scoring).
- Candidates: HOG and the HSV histogram are each L2-normalised before concatenation (cosine
  distance), so the 1,764-d HOG block does not swamp the 256-d colour block; ties are broken
  by index so reruns are identical.
- IDs, labels, paths, sessions and frame numbers are never model inputs.

## Reference

V. Lomonaco and D. Maltoni, "CORe50: A new dataset and benchmark for continuous object
recognition," in *Proc. CoRL*, PMLR 78, pp. 17–26, 2017.
