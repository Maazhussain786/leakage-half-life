"""Candidate retrieval (kNN), pair ground truth and the six pair features."""
import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from skimage.metrics import structural_similarity

PAIR_FEATURES = ["phash_dist", "dhash_dist", "hog_cos", "hist_intersect", "hist_chisq", "ssim"]
DUP, NOT_DUP, AMBIGUOUS = 1, 0, -1


def _l2(X):
    X = np.asarray(X, dtype=np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def knn_indices(dist_fn, n, k, block=1024):
    """Exact kNN by brute force; ties broken by index so reruns are identical."""
    nbrs = np.empty((n, k), dtype=np.int64)
    for s in range(0, n, block):
        D = dist_fn(slice(s, min(s + block, n)))
        D[np.arange(D.shape[0]), np.arange(s, s + D.shape[0])] = np.inf   # no self-match
        nbrs[s:s + D.shape[0]] = np.argsort(D, axis=1, kind="stable")[:, :k]
    return nbrs


def candidate_pairs(F, idx, k):
    """Union of k-NN by cosine distance on [HOG, HSV hist] and k-NN by Hamming
    distance on pHash bits, among the rows `idx` only. Returns global (i<j) pairs.

    HOG and the histogram are L2-normalised separately before concatenation so
    the 1,764-d HOG block does not swamp the 256-d colour block.
    """
    idx = np.asarray(idx)
    X = np.hstack([_l2(F["hog"][idx]), _l2(F["hist"][idx])]) / np.sqrt(2.0)
    B = F["phash"][idx].astype(np.float64)
    n = len(idx)
    cos = knn_indices(lambda sl: 1.0 - X[sl] @ X.T, n, k)
    ham = knn_indices(lambda sl: B[sl] @ (1 - B).T + (1 - B[sl]) @ B.T, n, k)
    loc = np.vstack([np.column_stack([np.repeat(np.arange(n), k), nb.ravel()]) for nb in (cos, ham)])
    loc = np.unique(np.sort(loc, axis=1), axis=0)
    return np.column_stack([idx[loc[:, 0]], idx[loc[:, 1]]])


def true_pairs(samples, idx):
    """All same-lineage pairs among rows `idx` (original-v1, original-v2, v1-v2)."""
    sub = samples.iloc[idx]
    out = []
    for _, g in sub.groupby("lineage_id", sort=True):
        r = np.sort(g.index.values)
        out += [(r[a], r[b]) for a in range(len(r)) for b in range(a + 1, len(r))]
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def pair_table(samples, P):
    """Ground truth and bookkeeping for pairs P (global row indices)."""
    a, b = samples.iloc[P[:, 0]], samples.iloc[P[:, 1]]
    same_lineage = a["lineage_id"].values == b["lineage_id"].values
    same_object = a["true_group_id"].values == b["true_group_id"].values
    y = np.where(same_lineage, DUP, np.where(same_object, AMBIGUOUS, NOT_DUP))
    va, vb = a["variant_type"].values, b["variant_type"].values
    # Pair type for positives: the variant compared with its original, or v1 vs v2.
    ptype = np.where(va == "original", vb, np.where(vb == "original", va, "easy_vs_hard"))
    return pd.DataFrame({"i": P[:, 0], "j": P[:, 1], "y": y,
                         "same_clip": a["clip_id"].values == b["clip_id"].values,
                         "pair_type": np.where(same_lineage, ptype, ""),
                         "partition_i": a["partition"].values, "partition_j": b["partition"].values})


def _ssim_chunk(G, I, J):
    return [structural_similarity(G[i] / 255.0, G[j] / 255.0, data_range=1.0) for i, j in zip(I, J)]


def pair_features(F, P, n_jobs=-1, chunk=4000):
    I, J = P[:, 0], P[:, 1]
    out = np.empty((len(P), len(PAIR_FEATURES)), dtype=np.float64)
    nbits = F["phash"].shape[1]
    out[:, 0] = (F["phash"][I] != F["phash"][J]).sum(1) / nbits
    out[:, 1] = (F["dhash"][I] != F["dhash"][J]).sum(1) / nbits
    Hi, Hj = F["hog"][I].astype(np.float64), F["hog"][J].astype(np.float64)
    out[:, 2] = (Hi * Hj).sum(1) / np.maximum(np.linalg.norm(Hi, axis=1) * np.linalg.norm(Hj, axis=1), 1e-12)
    hist = F["hist"]
    out[:, 3] = [cv2.compareHist(hist[i], hist[j], cv2.HISTCMP_INTERSECT) for i, j in zip(I, J)]
    out[:, 4] = [cv2.compareHist(hist[i], hist[j], cv2.HISTCMP_CHISQR_ALT) for i, j in zip(I, J)]
    parts = Parallel(n_jobs=n_jobs)(delayed(_ssim_chunk)(F["gray"], I[s:s + chunk], J[s:s + chunk])
                                    for s in range(0, len(P), chunk))
    out[:, 5] = np.concatenate([np.asarray(p, dtype=np.float64) for p in parts]) if parts else []
    return out
