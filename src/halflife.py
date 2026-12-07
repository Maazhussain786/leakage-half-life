"""RQ2 and RQ3: leakage half-life on a fixed test set (block-and-buffer design).

One object per category is held out. One of its 4 sessions is reserved (no test
frames); in each of its other 3 clips (30 kept frames, 0.5 s apart) the test block is
the 5 frames at one end of the clip. Each leak condition adds one block of 5 frames per
test clip to the training set:

    synthetic_easy / synthetic_hard   edited copies of the 5 test frames (gap 0)
    gap_<t>s                          5 consecutive frames of the same clip whose nearest
                                      frame is exactly t seconds beyond the test block
    other_session                     5 consecutive frames of the reserved session's clip
                                      (same object, different day, no test frames in it)
    clean                             5 frames of other objects of the same category

Because the test frames sit in one block and the leaked frames in another, no leaked
frame is closer than t to ANY test frame of its clip (a one-to-one partner per test
frame does not guarantee this: a "far" partner of one test frame can be the next frame
of another). Every training set is the same shared block of other-object frames plus
one leaked block, so sizes and class counts are equal across conditions. The accuracy
gain over `clean` is the leakage inflation; its fall with the buffer gives the half-life.
"""
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import curve_fit
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score

from .classify import held_out_objects, make_classifier
from .data import frame_meta


# ---------------------------------------------------------------- conditions
def gap_name(seconds):
    return f"gap_{seconds:g}s"


def step_seconds(cfg):
    return cfg["data"]["frame_step"] / cfg["halflife"]["fps"]


def gap_steps(cfg):
    """Gaps in kept-frame steps (0.5 s each), checked to be whole steps."""
    dt = step_seconds(cfg)
    steps = [g / dt for g in cfg["halflife"]["gaps_s"]]
    assert all(abs(s - round(s)) < 1e-9 for s in steps), "gaps must be multiples of the kept-frame step"
    return [int(round(s)) for s in steps]


def leak_conditions(cfg):
    return (["synthetic_easy", "synthetic_hard"] + [gap_name(g) for g in cfg["halflife"]["gaps_s"]]
            + ["other_session"])


def condition_dt(cond):
    """Buffer in seconds (0 for edited copies, inf for another session, NaN for clean)."""
    if cond.startswith("synthetic"):
        return 0.0
    if cond.startswith("gap_"):
        return float(cond[4:-1])
    return np.inf if cond == "other_session" else np.nan


# ---------------------------------------------------------------- fixed test + leaked blocks
def clip_positions(samples):
    """0-based position of each original frame inside its clip (30 per clip); -1 for variants."""
    is_orig = (samples["variant_type"] == "original").values
    meta = frame_meta(samples)
    pos = np.full(len(samples), -1, dtype=int)
    o = pd.DataFrame({"clip": samples["clip_id"].values[is_orig], "frame": meta["frame"].values[is_orig]})
    pos[is_orig] = o.groupby("clip")["frame"].rank(method="first").astype(int).values - 1
    return pos


def build_sets(samples, seed, cfg):
    """Fixed test slots and their leaked blocks for one seed.

    Returns (slots, shared). `slots` has one row per test frame: the test row,
    bookkeeping (category, object, session, clip, position, edge = steps from the test
    block's inner edge) and one column per condition with the leaked frame assigned to
    that slot (slot j of a block). `shared` is the common training block. All row
    numbers index `samples` (originals + variants, RangeIndex).
    """
    d, hc = cfg["data"], cfg["halflife"]
    m = hc["block_frames"]
    rng = np.random.default_rng(seed)
    meta = frame_meta(samples)
    pos = clip_positions(samples)
    is_orig = (samples["variant_type"] == "original").values
    clip, label, obj = samples["clip_id"].values, samples["label"].values, meta["object"].values
    lineage, tier = samples["lineage_id"].values, samples["tier"].values
    n_pos = int(pos.max()) + 1
    assert (pd.Series(clip[is_orig]).value_counts() == n_pos).all(), "every clip must have the same length"
    steps = gap_steps(cfg)
    assert m - 1 + max(steps) + m <= n_pos, "leaked block for the largest gap must fit in the clip"
    copy_of = {(lin, t): r for r, lin, t in zip(range(len(samples)), lineage, tier) if t in ("easy", "hard")}
    held = held_out_objects(seed, len(d["categories"]), d["objects_per_category"])

    slots = []
    for c, o in enumerate(held):
        rows_o = np.flatnonzero(is_orig & (obj == o))
        all_clips = sorted(set(clip[rows_o]))
        at = {cl: {pos[r]: r for r in rows_o[clip[rows_o] == cl]} for cl in all_clips}
        # One session of the object is kept out of testing; it is the only source of
        # other_session frames, so those frames are never same-clip with any test frame.
        reserve = all_clips[rng.integers(len(all_clips))]
        clips = [cl for cl in all_clips if cl != reserve]
        # Test block at the start (flip=False) or the end (flip=True) of each test clip.
        flip = {cl: bool(rng.integers(2)) for cl in clips}
        place = {cl: (lambda p, f=flip[cl]: n_pos - 1 - p if f else p) for cl in clips}
        # The reserve clip is cut into blocks of m consecutive frames; each test clip gets a different one.
        blocks = rng.choice(n_pos // m, size=len(clips), replace=False)
        for ci, cl in enumerate(clips):
            P = place[cl]
            for j in range(m):                                       # j = steps from the inner edge
                r = at[cl][P(m - 1 - j)]
                s = {"test": r, "category": c, "object": o, "session": int(meta["session"].values[r]),
                     "clip": cl, "position": int(pos[r]), "edge": j, "reserve_clip": reserve,
                     "synthetic_easy": copy_of[(lineage[r], "easy")],
                     "synthetic_hard": copy_of[(lineage[r], "hard")],
                     "other_session": at[reserve][int(blocks[ci]) * m + j]}
                for g, k in zip(hc["gaps_s"], steps):
                    s[gap_name(g)] = at[cl][P(m - 1 + k + j)]
                slots.append(s)
    slots = pd.DataFrame(slots)

    # Shared block and clean extras: frames of the other objects of each category.
    shared, clean = [], np.empty(len(slots), dtype=np.int64)
    n_sh = hc["shared_clean_per_category"]
    for c, o in enumerate(held):
        pool = rng.permutation(np.flatnonzero(is_orig & (label == c) & (obj != o)))
        idx = np.flatnonzero(slots["category"].values == c)
        assert len(pool) >= n_sh + len(idx)
        shared.append(pool[:n_sh])
        clean[idx] = pool[n_sh:n_sh + len(idx)]
    slots["clean"] = clean
    shared = np.concatenate(shared)
    check_sets(slots, shared, samples, cfg)
    return slots, shared


def nearest_test_gap(slots, rows, samples):
    """Steps from each row in `rows` to the nearest test frame of its clip (inf if none)."""
    pos, clip = clip_positions(samples), samples["clip_id"].values
    tests = slots.groupby("clip")["position"].apply(np.array).to_dict()
    return np.array([np.abs(tests[clip[r]] - pos[r]).min() if clip[r] in tests and pos[r] >= 0 else np.inf
                     for r in rows])


def check_sets(slots, shared, samples, cfg):
    meta = frame_meta(samples)
    label, lineage = samples["label"].values, samples["lineage_id"].values
    session, obj = meta["session"].values, meta["object"].values
    t = slots["test"].values
    assert len(set(t)) == len(t)
    for cond in ["clean"] + leak_conditions(cfg):
        p = slots[cond].values
        tr = np.concatenate([shared, p])
        assert len(set(tr)) == len(tr), f"{cond}: duplicate training rows"
        assert not set(tr) & set(t), f"{cond}: a test frame is in the training set"
        assert (label[p] == label[t]).all(), f"{cond}: leaked frame from another category"
        counts = np.bincount(label[tr], minlength=len(cfg["data"]["categories"]))
        assert (counts == counts[0]).all(), f"{cond}: class counts differ"
        if cond.startswith("gap_"):
            k = int(round(condition_dt(cond) / step_seconds(cfg)))
            near = nearest_test_gap(slots, p, samples)
            assert (samples["clip_id"].values[p] == slots["clip"].values).all()
            assert (near == k + slots["edge"].values).all() and near.min() == k, cond
        if cond.startswith("synthetic"):
            assert (lineage[p] == lineage[t]).all(), cond
        if cond == "other_session":
            assert (obj[p] == slots["object"].values).all() and (session[p] != session[t]).all()
            assert not set(samples["clip_id"].values[p]) & set(slots["clip"]), "other_session clip has test frames"
    assert not set(slots["object"]) & set(obj[np.concatenate([shared, slots["clean"].values])]), \
        "clean rows must come from other objects"


def training_rows(slots, shared, cond, flagged=None):
    """Shared block + the condition's leaked block; leaked frames an auditor `flagged`
    are replaced by their slot's clean frame (same category, so sizes and class counts
    stay fixed). If every frame is flagged the result equals the clean training set."""
    p = slots[cond].values
    if flagged is not None:
        p = np.where(flagged, slots["clean"].values, p)
    return np.concatenate([shared, p])


# ---------------------------------------------------------------- classifier fits
def fit_predict(clf, seed, ccfg, X, y, tr, te, inner_jobs=2):
    model = make_classifier(clf, seed, ccfg)
    if isinstance(model, RandomForestClassifier):
        model.set_params(n_jobs=inner_jobs)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X[tr], y[tr])
    if isinstance(model, RandomForestClassifier):
        model.set_params(n_jobs=1)          # fixed summation order at predict time
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return model.predict(X[te]), converged


def run_jobs(jobs, ccfg, X, y, n_jobs=9):
    """jobs: (clf, seed, tr, te). Identical (clf, seed, tr, te) jobs are fitted once."""
    key = [(clf, seed, hash(tr.tobytes()), hash(te.tobytes())) for clf, seed, tr, te in jobs]
    first = {}
    for i, k in enumerate(key):
        first.setdefault(k, i)
    uniq = sorted(set(first.values()))
    out = Parallel(n_jobs=min(n_jobs, len(uniq)))(
        delayed(fit_predict)(jobs[i][0], jobs[i][1], ccfg, X, y, jobs[i][2], jobs[i][3]) for i in uniq)
    res = dict(zip(uniq, out))
    return [res[first[k]] for k in key], len(uniq)


def scores(y_true, pred):
    return {"accuracy": float((pred == y_true).mean()),
            "macro_f1": float(f1_score(y_true, pred, average="macro"))}


# ---------------------------------------------------------------- decay fit + bootstrap
def decay(t, c, a, h):
    """Inflation at buffer t: floor c plus a part a that halves every h seconds."""
    return c + a * np.power(2.0, -t / h)


def fit_decay(t, infl):
    t, infl = np.asarray(t, float), np.asarray(infl, float)
    p0 = [infl[-1], max(infl[0] - infl[-1], 1e-3), 1.0]
    try:
        popt, _ = curve_fit(decay, t, infl, p0=p0, bounds=([-100.0, 0.0, 0.05], [100.0, 200.0, 100.0]),
                            maxfev=20000)
    except RuntimeError:
        return np.full(3, np.nan)
    return popt


def cluster_bootstrap(correct, clips, B, seed):
    """Clip-level bootstrap of accuracy.

    correct: {seed: bool array (n_settings, n_slots)}; clips: {seed: clip id per slot}.
    Clips (not frames) are resampled, since frames of one clip are correlated. Each
    replicate resamples every seed's clips and averages the seed accuracies.
    Returns an array (B, n_settings) of mean accuracies.
    """
    rng = np.random.default_rng(seed)
    out = np.zeros((B, next(iter(correct.values())).shape[0]))
    for s, C in correct.items():
        cl = pd.Series(clips[s])
        members = [np.flatnonzero(cl.values == u) for u in cl.unique()]
        for b in range(B):
            pick = rng.integers(len(members), size=len(members))
            idx = np.concatenate([members[j] for j in pick])
            out[b] += C[:, idx].mean(axis=1)
    return out / len(correct)
