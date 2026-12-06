"""Pair-level duplicate detectors: a pHash threshold baseline and a logistic regression."""
import hashlib

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pairs import PAIR_FEATURES


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def phash_bits(X):
    """Integer pHash Hamming distance (feature 0 is distance / 64)."""
    return np.rint(X[:, PAIR_FEATURES.index("phash_dist")] * 64).astype(int)


def threshold_grid(dcfg):
    g = dcfg["threshold_grid"]
    return np.round(np.arange(g["start"], g["stop"] + 1e-9, g["step"]), 2)


def select_tau(X_val, y_val, tau_max):
    d = phash_bits(X_val)
    sweep = [(tau, f1_score(y_val, d <= tau, zero_division=0)) for tau in range(tau_max + 1)]
    return max(sweep, key=lambda r: r[1]), sweep          # first (smallest) tau on ties


def fit_lr(X_tr, y_tr, dcfg):
    lr = dcfg["lr"]
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(C=lr["C"], penalty="l2", class_weight="balanced",
                                            max_iter=lr["max_iter"]))
    return pipe.fit(X_tr, y_tr)


def select_threshold(p_val, y_val, grid):
    sweep = [(float(t), f1_score(y_val, p_val >= t, zero_division=0)) for t in grid]
    return max(sweep, key=lambda r: r[1]), sweep


def scores(model, X):
    """(hard decision, ranking score) for a frozen detector."""
    if model["kind"] == "phash_threshold":
        d = phash_bits(X)
        return d <= model["tau"], -d.astype(float)
    p = model["pipeline"].predict_proba(X)[:, 1]
    return p >= model["threshold"], p


def pair_metrics(y, pred, score):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "average_precision": average_precision_score(y, score)}


def freeze(model, path):
    joblib.dump(model, path)
    return sha256(path)


def load_frozen(path, expected_sha):
    got = sha256(path)
    if got != expected_sha:
        raise RuntimeError(f"{path} changed after freezing: {got} != {expected_sha}")
    return joblib.load(path)
