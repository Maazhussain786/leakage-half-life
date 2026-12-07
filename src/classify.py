"""Category classifiers, split construction and the fixed-test control."""
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from .data import frame_meta

CLASSIFIERS = ["linear_svm", "random_forest"]


def make_classifier(name, seed, ccfg):
    if name == "linear_svm":
        # scikit-learn 1.7.2 accepts dual in {"auto", True, False}. "auto" picks the
        # primal solver here (n_samples > n_features), but on these 2,020-d features
        # a primal iteration took ~1 s and 20 iterations did not converge, while the
        # dual solver converged in ~2,300 iterations (< max_iter). The dual solver
        # shuffles coordinates, so random_state is fixed for reproducibility.
        return make_pipeline(StandardScaler(),
                             LinearSVC(C=ccfg["svm"]["C"], max_iter=ccfg["svm"]["max_iter"], dual=True,
                                       random_state=seed))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=ccfg["rf"]["n_estimators"], random_state=seed, n_jobs=-1)
    raise ValueError(name)


def fit_eval(name, seed, ccfg, X, y, tr, te):
    """Fit on rows `tr` only (scaler included), score on rows `te`."""
    t0 = time.perf_counter()
    model = make_classifier(name, seed, ccfg)
    X_te, y_te = X[te], y[te]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X[tr], y[tr])
    if isinstance(model, RandomForestClassifier):
        model.set_params(n_jobs=1)          # fixed summation order at predict time
    pred = model.predict(X_te)
    runtime = time.perf_counter() - t0
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return {"accuracy": accuracy_score(y_te, pred),
            "macro_f1": f1_score(y_te, pred, average="macro"),
            "precision": precision_score(y_te, pred, average="macro", zero_division=0),
            "recall": recall_score(y_te, pred, average="macro", zero_division=0),
            "f1": f1_score(y_te, pred, average="macro"),
            "average_precision": np.nan,
            "runtime_s": runtime}, converged


def run_fits(jobs, ccfg, X, y, n_jobs=9):
    """Run (classifier, seed, tr, te) fits in parallel; each fit is seeded, so order
    and parallelism do not change the results."""
    return Parallel(n_jobs=min(n_jobs, len(jobs)))(
        delayed(fit_eval)(clf, seed, ccfg, X, y, tr, te) for clf, seed, tr, te in jobs)


def held_out_objects(seed, n_categories, per_category):
    """One object per category, drawn with `seed` (shared by the reference split and the control)."""
    rng = np.random.default_rng(seed)
    return [c * per_category + 1 + int(rng.integers(per_category)) for c in range(n_categories)]


def split_indices(kind, originals, seed, cfg, auditor_groups=None):
    y = originals["label"].values
    n = len(y)
    if kind == "random":
        sss = StratifiedShuffleSplit(n_splits=1, test_size=cfg["classify"]["test_size"], random_state=seed)
        return next(sss.split(np.zeros(n), y))
    if kind == "reference_group":
        held = held_out_objects(seed, len(cfg["data"]["categories"]), cfg["data"]["objects_per_category"])
        te = frame_meta(originals)["object"].isin(held).values
        return np.flatnonzero(~te), np.flatnonzero(te)
    if kind == "auditor_group":
        sgkf = StratifiedGroupKFold(n_splits=cfg["classify"]["auditor_n_splits"], shuffle=True, random_state=seed)
        return next(sgkf.split(np.zeros(n), y, auditor_groups))
    raise ValueError(kind)


def fixed_test_sets(samples, seed, cfg):
    """Fixed test set plus the extra rows that complete each training set.

    `samples` is the full table (originals + variants, RangeIndex); all returned
    arrays are row indices into it. Every training set is shared_clean + one extra
    block of 60 per category, so sizes and class counts match across conditions.
    """
    fc, d = cfg["fixed_test"], cfg["data"]
    rng = np.random.default_rng(seed)
    meta = frame_meta(samples)
    is_orig = (samples["variant_type"] == "original").values
    held = held_out_objects(seed, len(d["categories"]), d["objects_per_category"])
    test, burst, shared, extra = [], [], [], []
    for c, obj in enumerate(held):
        rows = np.flatnonzero(is_orig & (meta["object"].values == obj))
        rows = rows[np.lexsort((meta["frame"].values[rows], meta["session"].values[rows]))]
        even, odd = rows[0::2][:fc["test_per_category"]], rows[1::2][:fc["test_per_category"]]
        assert len(even) == len(odd) == fc["test_per_category"]
        # The burst neighbour is the next kept frame (10 raw frames later) of the same clip.
        assert (samples["clip_id"].values[even] == samples["clip_id"].values[odd]).all()
        test.append(even)
        burst.append(odd)
        pool = rng.permutation(np.flatnonzero(is_orig & (samples["label"].values == c)
                                              & (meta["object"].values != obj)))
        n_sh = fc["shared_clean_per_category"]
        shared.append(pool[:n_sh])
        extra.append(pool[n_sh:n_sh + fc["extra_per_category"]])
    test, burst, shared, extra = map(np.concatenate, (test, burst, shared, extra))
    easy = samples.index[(samples["tier"] == "easy").values]
    v1_of = dict(zip(samples.loc[easy, "lineage_id"], easy))
    synth = np.array([v1_of[s] for s in samples["sample_id"].values[test]])
    assert not set(test) & (set(shared) | set(extra) | set(burst)) and not set(shared) & set(extra)
    assert (samples["label"].values[synth] == samples["label"].values[test]).all()
    return {"test": test, "shared": shared, "clean": extra, "burst_leak": burst, "synthetic_leak": synth}
