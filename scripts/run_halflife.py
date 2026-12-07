"""Final-paper experiments: "Copies Are Not Neighbours" (classical ML only).

    .venv/Scripts/python scripts/run_halflife.py        (from image_module/, after run_all.py)

RQ1  transfer: pair detectors trained on edited copies vs on neighbouring frames,
     each scored on both kinds of positive pair (2x2 table).
RQ2  leakage half-life: on a fixed test set (5 frames at one end of 3 clips per held-out object),
     accuracy inflation from a leaked block of 5 frames placed a buffer of 0.5 s ... 10 s
     beyond the test block, with edited copies (buffer 0) and a block from the object's
     4th session, which holds no test frames (buffer = days), as reference points.
RQ3  harm vs detection: an auditor compares every leaked frame with every test frame;
     we measure which links it finds, how much inflation is left after replacing the
     frames it flags with clean frames, and which harmful leaks (a test frame turned
     from wrong to right) it misses.

Reads data/samples_*.csv and the midterm frozen detectors written by run_all.py;
writes results/halflife/ and data/derived/features_cache.npz. Midterm files are not touched.
"""
import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import classify, detectors, features, halflife, pairs, transfer  # noqa: E402
from src.config import abspath, load_config  # noqa: E402

OUT = "results/halflife"
CLEANING_AUDITORS = ["midterm_phash_tau8", "midterm_lr", "lr_natural"]
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def write_csv(df, name, **kw):
    path = abspath(f"{OUT}/{name}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n", **kw)


def load_samples():
    o = pd.read_csv(abspath("data/samples_originals.csv"))
    v = pd.read_csv(abspath("data/samples_variants.csv"))
    return pd.concat([o, v], ignore_index=True)


def load_features(samples, cfg):
    """Per-image features, cached; the cache is keyed on the sample table and feature config."""
    key = hashlib.sha256(("\n".join(samples["sample_id"] + "|" + samples["payload"])
                          + repr(cfg["features"])).encode()).hexdigest()
    path = abspath("data/derived/features_cache.npz")
    if os.path.exists(path):
        z = np.load(path)
        if str(z["key"]) == key:
            log("features: loaded cache")
            return {k: z[k] for k in ("phash", "dhash", "hog", "hist", "gray")}
    F = features.compute_features(samples, cfg)
    np.savez(path, key=np.array(key), **F)
    log(f"features: computed for {len(samples)} images and cached")
    return F


# ---------------------------------------------------------------- RQ1
def run_transfer(samples, F, cfg):
    rng = np.random.default_rng(cfg["seed"])
    parts = {p: transfer.partition_pairs(samples, F, p, cfg, rng) for p in ("train", "val", "test")}
    for p, d in parts.items():
        log(f"RQ1 {p}: {len(d['pos']['synthetic'])} synthetic +, {len(d['pos']['natural'])} natural +, "
            f"{len(d['neg'])} negatives ({d['n_hard']} hard k-NN)")
    models = transfer.train_detectors(parts["train"], parts["val"], cfg["detector"])
    frozen = pd.read_csv(abspath("results/diagnostics/frozen_detectors.csv")).set_index("detector")
    for name, src in (("midterm_phash_tau8", "baseline_phash"), ("midterm_lr", "lr")):
        m = detectors.load_frozen(abspath(frozen.at[src, "file"]), frozen.at[src, "sha256"])
        models[name] = {**m, "val_f1": frozen.at[src, "val_f1"], "trained_on": "synthetic (midterm protocol)"}

    res = pd.DataFrame(transfer.evaluate(models, parts["test"]))
    ci = pd.DataFrame(transfer.bootstrap_ap(models, parts["test"], cfg["halflife"]["bootstrap"], cfg["seed"]))
    res = res.merge(ci, on=["detector", "test_positives"])
    write_csv(res, "rq1_transfer.csv")
    write_csv(pd.DataFrame(transfer.candidate_recall(samples, F, "test", cfg, parts["test"]["pos"])),
              "rq1_candidate_recall.csv")
    os.makedirs(abspath(f"{OUT}/models"), exist_ok=True)
    rows = []
    for name, m in models.items():
        path = f"{OUT}/models/{name}.joblib"
        if not name.startswith("midterm"):
            sha = detectors.freeze({k: v for k, v in m.items() if k != "val_f1"}, abspath(path))
        else:
            path, sha = "results/models/(midterm frozen)", ""
        rows.append({"detector": name, "trained_on": m["trained_on"], "file": path, "sha256": sha,
                     "operating_point": m.get("threshold", m.get("tau")), "val_f1": m["val_f1"]})
    write_csv(pd.DataFrame(rows), "rq1_detectors.csv")
    for r in res.itertuples():
        log(f"RQ1 {r.detector:20s} on {r.test_positives:9s}: AP={r.average_precision:.4f} "
            f"R={r.recall:.4f} P={r.precision:.4f}")
    return models


# ---------------------------------------------------------------- RQ2 + RQ3
def pair_kinds(samples, P, cfg):
    """Kind of each (training row, test row) pair and, for same-clip frames, its time gap."""
    a, b = P[:, 0], P[:, 1]
    pos = halflife.clip_positions(samples)
    lin, tier = samples["lineage_id"].values, samples["tier"].values
    clip, obj = samples["clip_id"].values, samples["true_group_id"].values
    kind = np.full(len(P), "other", dtype=object)
    gap = np.full(len(P), np.nan)
    both = (pos[a] >= 0) & (pos[b] >= 0)
    same_clip = both & (clip[a] == clip[b])
    kind[same_clip] = "same_clip"
    gap[same_clip] = np.abs(pos[a] - pos[b])[same_clip] * halflife.step_seconds(cfg)
    kind[both & ~same_clip & (obj[a] == obj[b])] = "same_object_other_session"
    kind[both & (obj[a] != obj[b])] = "different_object"
    copy = lin[a] == lin[b]
    kind[copy] = np.where(tier[a][copy] == "easy", "copy_easy", "copy_hard")
    return kind, gap


def run_halflife(samples, F, cfg, models):
    hc, ccfg = cfg["halflife"], cfg["classify"]
    conds = ["clean"] + halflife.leak_conditions(cfg)
    X, y = features.classifier_matrix(F), samples["label"].values
    sid = samples["sample_id"].values

    sets, slot_rows, flag_rows, pair_rows, sim_rows = {}, [], [], [], []
    flags, linked = {}, {}           # (seed, cond, auditor) -> bool per leaked frame / per test frame
    for seed in hc["seeds"]:
        slots, shared = halflife.build_sets(samples, seed, cfg)
        sets[seed] = (slots, shared)
        out = slots.copy()
        for c in ["test"] + conds:
            out[c] = sid[slots[c].values]
        slot_rows.append(out.assign(seed=seed))
        # The auditor compares every leaked frame of every condition with every test frame.
        T = slots["test"].values
        L = np.unique(np.concatenate([slots[c].values for c in halflife.leak_conditions(cfg)]))
        P = np.column_stack([np.repeat(L, len(T)), np.tile(T, len(L))])
        Xp = pairs.pair_features(F, P)
        kind, gap = pair_kinds(samples, P, cfg)
        key = pd.DataFrame({"kind": kind, "gap_s": gap})
        sim_rows.append(pd.concat([key, pd.DataFrame(Xp, columns=pairs.PAIR_FEATURES)], axis=1)
                        .groupby(["kind", "gap_s"], dropna=False).agg(["sum", "count"]))
        at = {r: i for i, r in enumerate(L)}
        obj = samples["true_group_id"].values
        same_obj = obj[L][:, None] == obj[T][None, :]
        for name, m in models.items():
            pred, _ = detectors.scores(m, Xp)
            pair_rows.append(key.assign(flag=pred).groupby(["kind", "gap_s"], dropna=False)["flag"]
                             .agg(pairs="size", flagged="sum").reset_index().assign(seed=seed, detector=name))
            M = pred.reshape(len(L), len(T))
            for cond in halflife.leak_conditions(cfg):
                rows = [at[r] for r in slots[cond].values]
                sub = M[rows]
                flags[(seed, cond, name)] = sub.any(axis=1)          # removal uses every link it makes
                linked[(seed, cond, name)] = (sub & same_obj[rows]).any(axis=0)   # a true link catches harm
                flag_rows.append({"seed": seed, "condition": cond, "dt_s": halflife.condition_dt(cond),
                                  "detector": name, "leaked_frames": len(sub),
                                  "leaked_flagged": int(sub.any(axis=1).sum()),
                                  "leaked_flagged_rate": sub.any(axis=1).mean(),
                                  "test_linked_rate": sub.any(axis=0).mean()})
        log(f"seed {seed}: {len(slots)} test frames from objects {sorted(set(slots['object']))}, "
            f"training size {len(shared) + len(slots)}, {len(P)} audited pairs")
    write_csv(pd.concat(slot_rows, ignore_index=True), "rq2_test_slots.csv")
    flag_df = pd.DataFrame(flag_rows)
    write_csv(flag_df, "rq3_flags_by_seed.csv")
    write_csv(flag_df.groupby(["detector", "condition"], sort=False)
              .agg(dt_s=("dt_s", "first"), leaked_frames=("leaked_frames", "sum"),
                   leaked_flagged=("leaked_flagged", "sum"), leaked_flagged_rate=("leaked_flagged_rate", "mean"),
                   leaked_flagged_rate_min=("leaked_flagged_rate", "min"),
                   leaked_flagged_rate_max=("leaked_flagged_rate", "max"),
                   test_linked_rate=("test_linked_rate", "mean")).reset_index(), "rq3_flags.csv")
    pr = pd.concat(pair_rows, ignore_index=True).groupby(["detector", "kind", "gap_s"], dropna=False)[
        ["pairs", "flagged"]].sum().reset_index()
    write_csv(pr.assign(flag_rate=pr.flagged / pr.pairs), "rq3_pair_detection.csv")
    sim = pd.concat(sim_rows).groupby(level=[0, 1], dropna=False).sum()
    sim_out = pd.DataFrame({f: sim[(f, "sum")] / sim[(f, "count")] for f in pairs.PAIR_FEATURES})
    sim_out.insert(0, "pairs", sim[(pairs.PAIR_FEATURES[0], "count")])
    write_csv(sim_out.reset_index(), "rq2_pair_similarity.csv")

    # Every fit: base conditions, then each auditor's cleaned version of each leak condition.
    settings = [(c, "none") for c in conds] + [(c, a) for a in CLEANING_AUDITORS
                                               for c in halflife.leak_conditions(cfg)]
    jobs, meta = [], []
    for seed in hc["seeds"]:
        slots, shared = sets[seed]
        te = slots["test"].values
        for cond, aud in settings:
            fl = None if aud == "none" else flags[(seed, cond, aud)]
            tr = halflife.training_rows(slots, shared, cond, fl)
            for clf in classify.CLASSIFIERS:
                jobs.append((clf, seed, tr, te))
                meta.append({"seed": seed, "classifier": clf, "condition": cond, "auditor": aud,
                             "n_train": len(tr), "leaked_replaced": 0 if fl is None else int(fl.sum())})
    log(f"fitting {len(jobs)} classifier runs ...")
    results, n_unique = halflife.run_jobs(jobs, ccfg, X, y)
    log(f"done ({n_unique} distinct fits; identical training sets reuse one fit)")

    runs, correct = [], {}
    for m, (clf, seed, tr, te), (pred, conv) in zip(meta, jobs, results):
        runs.append({**m, **halflife.scores(y[te], pred), "converged": conv})
        correct[(clf, seed, m["condition"], m["auditor"])] = pred == y[te]
    runs = pd.DataFrame(runs)
    write_csv(runs, "rq2_rq3_runs.csv")
    preds = [pd.DataFrame({"seed": k[1], "classifier": k[0], "condition": k[2], "auditor": k[3],
                           "test_sample": sid[sets[k[1]][0]["test"].values], "correct": v.astype(int)})
             for k, v in correct.items()]
    write_csv(pd.concat(preds, ignore_index=True), "rq2_rq3_predictions.csv.gz", compression="gzip")
    if not runs["converged"].all():
        log(f"WARNING: {int((~runs['converged']).sum())} runs did not converge")
    summarise(runs, correct, sets, settings, cfg)
    by_nearest_gap(correct, sets, cfg)
    harm(correct, linked, cfg)


def summarise(runs, correct, sets, settings, cfg):
    hc = cfg["halflife"]
    gaps = [halflife.gap_name(g) for g in hc["gaps_s"]]
    clips = {s: sets[s][0]["clip"].values for s in hc["seeds"]}
    summary, fits = [], []
    for clf in classify.CLASSIFIERS:
        C = {s: np.stack([correct[(clf, s, c, a)] for c, a in settings]) for s in hc["seeds"]}
        point = np.mean([C[s].mean(axis=1) for s in hc["seeds"]], axis=0)
        boot = halflife.cluster_bootstrap(C, clips, hc["bootstrap"], cfg["seed"])
        clean = settings.index(("clean", "none"))
        infl_pt, infl_bt = 100 * (point - point[clean]), 100 * (boot - boot[:, [clean]])
        r = runs[runs.classifier == clf]
        for i, (cond, aud) in enumerate(settings):
            acc = r[(r.condition == cond) & (r.auditor == aud)].set_index("seed")["accuracy"]
            base = settings.index((cond, "none"))
            removed = (np.nan if aud == "none" or infl_pt[base] == 0
                       else 1 - infl_pt[i] / infl_pt[base])
            summary.append({"classifier": clf, "condition": cond, "auditor": aud,
                            "dt_s": halflife.condition_dt(cond),
                            "acc_mean": acc.mean(), "acc_std": acc.std(ddof=1),
                            "inflation_pp": infl_pt[i],
                            "inflation_ci_low": np.percentile(infl_bt[:, i], 2.5),
                            "inflation_ci_high": np.percentile(infl_bt[:, i], 97.5),
                            "inflation_removed_frac": removed})
        idx = [settings.index((g, "none")) for g in gaps]
        t = np.array(hc["gaps_s"], float)
        c, a, h = halflife.fit_decay(t, infl_pt[idx])
        pred = halflife.decay(t, c, a, h)
        ss_res, ss_tot = ((infl_pt[idx] - pred) ** 2).sum(), ((infl_pt[idx] - infl_pt[idx].mean()) ** 2).sum()
        bt = np.array([halflife.fit_decay(t, row) for row in infl_bt[:, idx]])
        ok = ~np.isnan(bt).any(axis=1)
        q = lambda col, p: np.percentile(bt[ok, col], p)  # noqa: E731
        fits.append({"classifier": clf, "floor_c_pp": c, "decaying_part_a_pp": a, "half_life_s": h,
                     "fitted_at_0s_pp": c + a, "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
                     "floor_ci_low": q(0, 2.5), "floor_ci_high": q(0, 97.5),
                     "a_ci_low": q(1, 2.5), "a_ci_high": q(1, 97.5),
                     "half_life_ci_low": q(2, 2.5), "half_life_ci_high": q(2, 97.5),
                     "half_life_median": q(2, 50),
                     "boot_ok": int(ok.sum()), "boot_at_bound": int(((bt[ok, 2] <= 0.051)
                                                                     | (bt[ok, 2] >= 99.9)).sum()),
                     "other_session_pp": infl_pt[settings.index(("other_session", "none"))],
                     "synthetic_easy_pp": infl_pt[settings.index(("synthetic_easy", "none"))],
                     "synthetic_hard_pp": infl_pt[settings.index(("synthetic_hard", "none"))]})
        log(f"RQ2 {clf}: half-life {h:.2f} s [{q(2, 2.5):.2f}, {q(2, 97.5):.2f}], floor {c:.1f} pp, "
            f"decaying part {a:.1f} pp, R2 {fits[-1]['r2']:.3f}")
    summary = pd.DataFrame(summary)
    write_csv(summary, "rq2_rq3_summary.csv")
    write_csv(pd.DataFrame(fits), "rq2_halflife_fit.csv")
    base = summary[summary.auditor == "none"]
    for r in base.itertuples():
        log(f"RQ2 {r.classifier:13s} {r.condition:15s} acc={r.acc_mean:.4f} "
            f"inflation={r.inflation_pp:+6.1f} pp [{r.inflation_ci_low:+.1f}, {r.inflation_ci_high:+.1f}]")


def by_nearest_gap(correct, sets, cfg):
    """Inflation per test frame against its nearest leaked frame: in condition gap_t the
    test frame at `edge` j (steps from its block's inner edge) is t + j*0.5 s from the
    nearest leaked frame."""
    rows = []
    dt = halflife.step_seconds(cfg)
    for clf in classify.CLASSIFIERS:
        for g in cfg["halflife"]["gaps_s"]:
            cond = halflife.gap_name(g)
            for j in range(cfg["halflife"]["block_frames"]):
                d = [correct[(clf, s, cond, "none")].astype(int)[e]
                     - correct[(clf, s, "clean", "none")].astype(int)[e]
                     for s in cfg["halflife"]["seeds"] for e in [sets[s][0]["edge"].values == j]]
                d = np.concatenate(d)
                rows.append({"classifier": clf, "condition": cond, "buffer_s": g, "edge": j,
                             "nearest_gap_s": g + j * dt, "test_frames": len(d), "inflation_pp": 100 * d.mean()})
    write_csv(pd.DataFrame(rows), "rq2_inflation_by_nearest_gap.csv")


def harm(correct, linked, cfg):
    """Per test frame: the leak is harmful if the frame is wrong with the clean training
    set and right with the leaky one (same seed, same classifier). The auditor catches it
    if it links the test frame to at least one leaked frame of the same object (a link to
    another object's frame is a false positive, not a catch)."""
    rows = []
    for clf in classify.CLASSIFIERS:
        for cond in halflife.leak_conditions(cfg):
            for aud in CLEANING_AUDITORS:
                n_h = n_hurt = n_link_h = n_fixed = 0
                for s in cfg["halflife"]["seeds"]:
                    cl, lk = correct[(clf, s, "clean", "none")], correct[(clf, s, cond, "none")]
                    harmful = ~cl & lk
                    n_h += int(harmful.sum())
                    n_hurt += int((cl & ~lk).sum())
                    n_link_h += int((harmful & linked[(s, cond, aud)]).sum())
                    n_fixed += int((harmful & ~correct[(clf, s, cond, aud)]).sum())
                rows.append({"classifier": clf, "condition": cond, "dt_s": halflife.condition_dt(cond),
                             "auditor": aud, "harmful_test_frames": n_h, "hurt_test_frames": n_hurt,
                             "harmful_linked": n_link_h,
                             "harmful_linked_frac": n_link_h / n_h if n_h else np.nan,
                             "harmful_missed_frac": 1 - n_link_h / n_h if n_h else np.nan,
                             "harmful_undone_by_cleaning_frac": n_fixed / n_h if n_h else np.nan})
    write_csv(pd.DataFrame(rows), "rq3_harm_vs_detection.csv")


def main():
    cfg = load_config()
    os.makedirs(abspath(OUT), exist_ok=True)
    samples = load_samples()
    F = load_features(samples, cfg)
    models = run_transfer(samples, F, cfg)
    run_halflife(samples, F, cfg, models)
    log("done")


if __name__ == "__main__":
    main()
