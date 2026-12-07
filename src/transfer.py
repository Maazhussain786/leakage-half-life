"""RQ1: do pair detectors trained on edited copies transfer to natural neighbouring frames?

Two kinds of positive pair, built inside each detector partition (train/val/test by object):
    synthetic   (original frame, one of its edited copies)
    natural     (frame, the next kept frame of the same clip, 0.5 s later)
Both share one negative set per partition: different-object pairs among the originals,
made of every k-NN candidate (hard negatives) plus as many random pairs.
Detectors are trained on one positive kind, tuned on the same kind in val, and scored
on both kinds in test, which gives the 2x2 transfer table.
"""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from . import detectors, pairs
from .halflife import clip_positions

POSITIVE_KINDS = ["synthetic", "natural"]


def originals_in(samples, partition):
    return np.flatnonzero((samples["partition"].values == partition)
                          & (samples["variant_type"].values == "original"))


def synthetic_pairs(samples, orig_rows, rng):
    """(original, one edited copy) per original; easy or hard copy drawn at random."""
    tier = samples["tier"].values
    rows_of = samples.groupby("lineage_id").indices
    lineage = samples["lineage_id"].values
    out = []
    for r in orig_rows:
        copies = [v for v in rows_of[lineage[r]] if tier[v] in ("easy", "hard")]
        assert len(copies) == 2
        out.append((r, copies[rng.integers(2)]))
    return np.sort(np.array(out, dtype=np.int64), axis=1)


def natural_pairs(samples, orig_rows, steps):
    """(frame, frame `steps` kept positions later in the same clip)."""
    pos = clip_positions(samples)
    clip = samples["clip_id"].values
    at = {(clip[r], pos[r]): r for r in orig_rows}
    out = [(r, at[(clip[r], pos[r] + steps)]) for r in orig_rows if (clip[r], pos[r] + steps) in at]
    return np.sort(np.array(out, dtype=np.int64), axis=1)


def negative_pairs(samples, F, orig_rows, k, per_hard, rng):
    """Different-object pairs: all k-NN candidates among `orig_rows` plus random ones."""
    obj = samples["true_group_id"].values
    C = pairs.candidate_pairs(F, orig_rows, k)
    hard = C[obj[C[:, 0]] != obj[C[:, 1]]]
    n = len(samples)
    have = set(hard[:, 0] * n + hard[:, 1])
    rand = []
    while len(rand) < per_hard * len(hard):
        i, j = np.sort(rng.choice(orig_rows, 2, replace=False))
        if obj[i] != obj[j] and i * n + j not in have:
            have.add(i * n + j)
            rand.append((i, j))
    return np.vstack([hard, np.array(rand, dtype=np.int64).reshape(-1, 2)]), len(hard)


def partition_pairs(samples, F, partition, cfg, rng):
    rows = originals_in(samples, partition)
    neg, n_hard = negative_pairs(samples, F, rows, cfg["detector"]["k_neighbours"],
                                 cfg["transfer"]["random_negatives_per_hard"], rng)
    pos = {"synthetic": synthetic_pairs(samples, rows, rng),
           "natural": natural_pairs(samples, rows, cfg["transfer"]["natural_gap_steps"])}
    feats = {k: pairs.pair_features(F, P) for k, P in pos.items()}
    return {"pos": pos, "X_pos": feats, "neg": neg, "X_neg": pairs.pair_features(F, neg), "n_hard": n_hard}


def stack(part, kinds):
    X = np.vstack([part["X_pos"][k] for k in kinds] + [part["X_neg"]])
    y = np.concatenate([np.ones(sum(len(part["X_pos"][k]) for k in kinds), int),
                        np.zeros(len(part["X_neg"]), int)])
    return X, y


def train_detectors(tr, va, dcfg):
    """Logistic regressions trained on synthetic, natural or both positive kinds,
    plus pHash thresholds tuned on each kind. Every operating point is picked by
    val F1 on the positive kind the detector was built for."""
    grid = detectors.threshold_grid(dcfg)
    models = {}
    for name, kinds in (("lr_synthetic", ["synthetic"]), ("lr_natural", ["natural"]),
                        ("lr_both", ["synthetic", "natural"])):
        pipe = detectors.fit_lr(*stack(tr, kinds), dcfg)
        Xv, yv = stack(va, kinds)
        (thr, f1), _ = detectors.select_threshold(pipe.predict_proba(Xv)[:, 1], yv, grid)
        models[name] = {"kind": "logreg", "pipeline": pipe, "threshold": thr, "val_f1": f1,
                        "trained_on": "+".join(kinds)}
    for kind in POSITIVE_KINDS:
        (tau, f1), _ = detectors.select_tau(*stack(va, [kind]), dcfg["tau_max"])
        models[f"phash_{kind}_tau"] = {"kind": "phash_threshold", "tau": int(tau), "val_f1": f1,
                                       "trained_on": f"{kind} (tau only)"}
    return models


def evaluate(models, te):
    rows = []
    for name, m in models.items():
        for kind in POSITIVE_KINDS:
            X, y = stack(te, [kind])
            pred, score = detectors.scores(m, X)
            hard = np.zeros(len(y), bool)
            hard[len(te["X_pos"][kind]):len(te["X_pos"][kind]) + te["n_hard"]] = True
            tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
            rows.append({"detector": name, "trained_on": m["trained_on"], "test_positives": kind,
                         "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
                         "average_precision": average_precision_score(y, score),
                         "roc_auc": roc_auc_score(y, score),
                         "precision": tp / max(tp + fp, 1), "recall": tp / int(y.sum()),
                         "f1": 2 * tp / max(2 * tp + fp + int(((~pred) & (y == 1)).sum()), 1),
                         "fpr_hard_negatives": float(pred[hard].mean()),
                         "fpr_random_negatives": float(pred[(y == 0) & ~hard].mean()),
                         "operating_point": m.get("threshold", m.get("tau"))})
    return rows


def bootstrap_ap(models, te, B, seed):
    """Pair-level percentile bootstrap (positives and negatives resampled separately)."""
    rng = np.random.default_rng(seed)
    out = []
    for name, m in models.items():
        for kind in POSITIVE_KINDS:
            X, y = stack(te, [kind])
            _, score = detectors.scores(m, X)
            P, N = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
            aps = []
            for _ in range(B):
                idx = np.concatenate([rng.choice(P, len(P)), rng.choice(N, len(N))])
                aps.append(average_precision_score(y[idx], score[idx]))
            out.append({"detector": name, "test_positives": kind,
                        "ap_ci_low": np.percentile(aps, 2.5), "ap_ci_high": np.percentile(aps, 97.5)})
    return out


def candidate_recall(samples, F, partition, cfg, pos):
    """Fraction of each positive kind that k-NN retrieval even proposes, with
    retrieval run over the partition's originals and edited copies together."""
    rows = np.flatnonzero(samples["partition"].values == partition)
    C = pairs.candidate_pairs(F, rows, cfg["detector"]["k_neighbours"])
    n = len(samples)
    have = set(C[:, 0] * n + C[:, 1])
    return [{"positives": kind, "pairs": len(P),
             "retrieved_by_knn": float(np.mean([a * n + b in have for a, b in P]))} for kind, P in pos.items()]
