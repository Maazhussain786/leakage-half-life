# Image Data Leakage Auditing

## 1. Introduction and related work

A test score means little if test images are not new to the model. In our earlier orange project, burst photos of one orange fell on both sides of a random split, and accuracy was misleadingly high. Each burst photo is a different file, so removing exact duplicates does not help. Kapoor and Narayanan [1] name non-independence between training and test data as a main leakage type, which motivates our group-aware splits. Barz and Denzler [2] found CIFAR test images with near-duplicates in training; like them, we detect leakage pair by pair, but we also measure its effect on accuracy. Perceptual hashes [3] give the baseline detector and a fast candidate index. HOG [4] describes shape. Colour histograms and histogram intersection [5] describe colour. SSIM [6] compares local structure. CORe50 [7] gives exact ground truth, because every frame has a known object and session. We ask whether classical ML can detect near-duplicate images across a split, and how keeping related images together changes accuracy.

## 2. Methodology and justification

**Data.** We use sessions 1, 4, 7 and 10 of CORe50 (128×128) and keep every 10th frame of each clip: 6,000 frames, 50 objects and 200 clips. Labels are categories, true groups are objects, and a clip is one object in one session. Detector partitions are by object (3 train, 1 validation, 1 test per category); a frame-level partition would itself leak.

**Variants.** Each original gets an easy variant (JPEG 30, brightness change, or 64-pixel down/up-sampling) and a hard variant (80% crop, horizontal flip, or blur plus JPEG 50), seeded per sample. Pairs are duplicates (same lineage), non-duplicates (different objects) or ambiguous (same object, other lineage; counted but excluded from training and scoring).

**Features and candidates.** Each image gets 64-bit pHash and dHash codes, HOG (1,764 values), an HSV histogram (256 bins) and a 64×64 grey image. Instead of all n(n−1)/2 pairs, we score each image's 10 nearest neighbours by cosine distance on [HOG, histogram] and by Hamming distance on pHash, within one partition. Pair features are the two hash distances, HOG cosine similarity, histogram intersection, chi-square distance and SSIM.

**Detectors.** The baseline flags pHash distance ≤ τ. Logistic regression applies a sigmoid to a weighted feature sum and minimises L2-regularised log-loss, on features standardised with training statistics only. Class weights offset the rarity of duplicates. Both thresholds are chosen by validation F1; the detectors are then frozen (SHA256) and run once on test. Accuracy rewards always answering "not duplicate", so we report precision, recall, F1 and average precision (AP).

**Grouping and splits.** The frozen detector links candidate pairs among all originals. Connected components of this graph (a simple clustering) form auditor groups, scored by the chance-corrected adjusted Rand index (ARI), which allows different group counts. Over seeds 42, 123 and 2026 we compare 80/20 splits: random (stratified), reference group (one object per category held out) and auditor group (StratifiedGroupKFold on auditor groups). Δ = Acc<sub>random</sub> − Acc<sub>reference</sub> and G = (Acc<sub>random</sub> − Acc<sub>auditor</sub>)/Δ.

**Classifiers.** Both use HOG plus the histogram (2,020 values) with fixed settings. A linear SVM finds the maximum-margin hyperplane, which suits many features; its scaler is fitted on training data only. A Random Forest averages 300 bagged trees with random feature subsets.

**Fixed-test control.** Split comparisons change training and test data together, so we also fix 600 test frames from one held-out object per category. Three 3,600-frame training sets share 3,000 frames and differ in 600: independent frames (clean), easy variants of the test frames (synthetic leak), or each test frame's next kept frame in its clip (burst leak).

## 3. Preliminary results

*Table 1. Detector rows use non-ambiguous test candidate pairs. Other rows give mean ± standard deviation over three seeds.*

| Experiment | Setting | Metric (%) | pHash baseline | Logistic regression |
|---|---|---|---|---|
| Duplicate detector | Test candidate pairs | P / R / F1 / AP | 99.6 / 65.1 / 78.7 / 70.7 | 85.6 / 81.0 / 83.2 / 91.2 |
| | | | **Linear SVM** | **Random Forest** |
| Split comparison | Random | Acc / macro-F1 | 68.5 ± 1.4 / 68.4 ± 1.4 | 82.6 ± 0.6 / 82.6 ± 0.5 |
| | Reference group | Acc / macro-F1 | 32.1 ± 3.2 / 31.4 ± 3.0 | 41.5 ± 5.4 / 39.4 ± 5.0 |
| | Auditor group | Acc / macro-F1 | 54.9 ± 15.9 / 54.3 ± 14.2 | 62.0 ± 21.3 / 61.3 ± 19.4 |
| Fixed test (600 frames) | Clean | Acc | 31.4 ± 2.4 | 39.7 ± 4.2 |
| | Synthetic leak | Acc | 88.9 ± 1.4 (+57.5 pp) | 97.8 ± 0.9 (+58.2 pp) |
| | Burst leak | Acc | 66.9 ± 6.4 (+35.6 pp) | 80.7 ± 5.2 (+41.0 pp) |

![Split comparison](../figures/split_comparison.png)

*Figure 1. Mean test accuracy (± std over three seeds) for each split and classifier.*

Logistic regression raised recall and AP over the pHash baseline but lost precision. pHash found every JPEG-30, blur and resize variant, but no flip or crop. Random splits scored 36.4 pp (SVM) and 41.1 pp (RF) above reference-group splits. Grouping gave ARI 0.016 against objects and 0.048 against clips, with 126 mixed-object groups. This grouping run includes detector-training objects, so it is a corpus diagnostic, not an independent test.

On the same 600 test frames, one burst neighbour per test frame added 35.6 and 41.0 pp, so this leakage clearly inflates accuracy. Those frames also show the test object, so the gain is not pure near-duplication. The auditor split is our main negative result: G was 0.37 (SVM) and 0.50 (RF), but its spread across seeds is too large to trust.

## 4. Challenges, revisions and remaining work

**Problems in this run.** (i) Retrieval found only 66.4% of test flip pairs, because pHash and HOG change under mirroring; we report candidate recall apart from detector recall. (ii) pHash missed all flips and crops; logistic regression recovered 93.0% of retrieved flip pairs. (iii) Histogram intersection has the largest weight (3.40), and 4,031 of 8,479 links among originals joined different objects from the same session, which share background, hand and lighting. (iv) The detector linked 19.3% of same-clip burst pairs; we count these as ambiguous, not as errors. (v) Chaining built mixed groups (largest: 942 frames, 47 objects), so auditor test folds held 5–38% of frames instead of 20%; we report G as unreliable instead of tuning on these results. (vi) The default LinearSVC solver was too slow; the dual solver converged in every run. Slow official downloads forced CRC-checked extraction of only the needed frames.

**Revisions to the synopsis.** We removed pretrained CNN features; the module is purely classical. We narrowed it to CORe50; CIFAR/ciFAIR and our orange dataset are deferred to later validation. We added a learned logistic regression detector, controlled variants for exact ground truth, and the fixed-test control, so that score drops are not all credited to leakage.

**Remaining work.** Manual review of detector errors; foreground-weighted colour, mirrored queries and mutual-neighbour edges; integration with the text and tabular modules; and the final report.

## References

[1] S. Kapoor and A. Narayanan, "Leakage and the reproducibility crisis in machine-learning-based science," *Patterns*, vol. 4, no. 9, 100804, 2023.

[2] B. Barz and J. Denzler, "Do we train on test data? Purging CIFAR of near-duplicates," *J. Imaging*, vol. 6, no. 6, 41, 2020.

[3] C. Zauner, "Implementation and benchmarking of perceptual image hash functions," Master's thesis, Upper Austria Univ. of Applied Sciences, Hagenberg, 2010.

[4] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. CVPR*, pp. 886–893, 2005.

[5] M. J. Swain and D. H. Ballard, "Color indexing," *Int. J. Computer Vision*, vol. 7, no. 1, pp. 11–32, 1991.

[6] Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, "Image quality assessment: From error visibility to structural similarity," *IEEE Trans. Image Processing*, vol. 13, no. 4, pp. 600–612, 2004.

[7] V. Lomonaco and D. Maltoni, "CORe50: A new dataset and benchmark for continuous object recognition," in *Proc. CoRL*, PMLR 78, pp. 17–26, 2017.
