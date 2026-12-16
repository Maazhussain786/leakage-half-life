"""Run every image-module experiment from scratch (CORe50, classical ML only).

    .venv/Scripts/python scripts/run_all.py          (from image_module/)

Regenerates data/derived/, data/samples_*.csv, results/ and figures/.
Order: originals -> variants -> features -> detectors fitted on train/val ->
freeze (joblib + SHA256) -> ONE test evaluation -> grouping -> split
comparison -> fixed-test control -> figure + table -> SHA256 manifest.
"""
import hashlib
import io
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import classify, data, detectors, features, grouping, pairs, report_figs, variants  # noqa: E402
from src.config import abspath, load_config  # noqa: E402

RUN_COLUMNS = ["data_type", "detector", "classifier", "split_type", "seed", "accuracy", "macro_f1",
               "precision", "recall", "f1", "average_precision", "runtime_s"]
T0 = time.perf_counter()


def log(msg):
    print(f"[{time.perf_counter() - T0:7.1f}s] {msg}", flush=True)


def write_csv(df, rel):
    path = abspath(rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")


def run_row(**kw):
    row = {c: kw.get(c, np.nan) for c in RUN_COLUMNS}
    row["data_type"] = "image"
    return row


def pair_keys(P, n):
    return P[:, 0].astype(np.int64) * n + P[:, 1]


# ---------------------------------------------------------------- data
def build_samples(cfg):
    originals = data.build_originals(cfg)
    assert originals["sample_id"].is_unique
    write_csv(originals, "data/samples_originals.csv")
    log(f"originals: {len(originals)} frames, {originals['true_group_id'].nunique()} objects, "
        f"{originals['clip_id'].nunique()} clips; partitions "
        f"{originals.groupby('partition')['true_group_id'].nunique().to_dict()} objects")
    var = variants.build_variants(originals, cfg)
    write_csv(var, "data/samples_variants.csv")
    log(f"variants: {var['variant_type'].value_counts().sort_index().to_dict()}")
    samples = pd.concat([originals, var], ignore_index=True)
    # Variants inherit the partition of their original.
    assert (samples.groupby("lineage_id")["partition"].nunique() == 1).all()
    return originals, samples


# ---------------------------------------------------------------- detectors
def candidate_stats(name, samples, idx, C, T):
    n, N = len(idx), len(samples)
    tab = pairs.pair_table(samples, C)
    in_c = np.isin(pair_keys(T, N), pair_keys(C, N))
    ttab = pairs.pair_table(samples, T)
    row = {"pair_set": name, "n_images": n, "all_pairs": n * (n - 1) // 2, "candidates": len(C),
           "fraction_examined": len(C) / (n * (n - 1) // 2), "true_pairs": len(T),
           "true_pairs_in_candidates": int(in_c.sum()), "candidate_recall": in_c.mean() if len(T) else np.nan,
           "cand_dup": int((tab.y == pairs.DUP).sum()), "cand_not_dup": int((tab.y == pairs.NOT_DUP).sum()),
           "cand_ambiguous": int((tab.y == pairs.AMBIGUOUS).sum()),
           "cand_ambiguous_same_clip": int(((tab.y == pairs.AMBIGUOUS) & tab.same_clip).sum())}
    by_type = [{"pair_set": name, "pair_type": t, "true_pairs": int(m.sum()),
                "candidate_recall": in_c[m.values].mean()} for t, m in
               ((t, ttab.pair_type == t) for t in sorted(ttab.pair_type.unique()))]
    return row, by_type


def partition_candidates(samples, F, cfg, name):
    idx = np.flatnonzero(samples["partition"].values == name)
    C = pairs.candidate_pairs(F, idx, cfg["detector"]["k_neighbours"])
    part = samples["partition"].values
    assert (part[C[:, 0]] == name).all() and (part[C[:, 1]] == name).all(), "pair crosses partitions"
    T = pairs.true_pairs(samples, idx)
    return idx, C, T


def fit_and_freeze(samples, F, cfg):
    dcfg, seed, N = cfg["detector"], cfg["seed"], len(samples)
    t0 = time.perf_counter()
    stats, by_type = [], []

    idx_tr, C_tr, T_tr = partition_candidates(samples, F, cfg, "train")
    s, b = candidate_stats("train", samples, idx_tr, C_tr, T_tr)
    stats.append(s)
    by_type += b
    # Train pairs = candidates U all true pairs U as many random different-object pairs.
    rng = np.random.default_rng(seed)
    have = set(pair_keys(C_tr, N)) | set(pair_keys(T_tr, N))
    obj = samples["true_group_id"].values
    neg = []
    while len(neg) < len(T_tr):
        i, j = np.sort(rng.choice(idx_tr, 2, replace=False))
        if obj[i] != obj[j] and i * N + j not in have:
            have.add(i * N + j)
            neg.append((i, j))
    P_tr = np.unique(np.vstack([C_tr, T_tr, np.array(neg)]), axis=0)
    tab_tr = pairs.pair_table(samples, P_tr)
    keep = (tab_tr.y != pairs.AMBIGUOUS).values
    X_tr, y_tr = pairs.pair_features(F, P_tr[keep]), tab_tr.y.values[keep]
    log(f"train pairs: {len(P_tr)} ({int(keep.sum())} after dropping ambiguous; {int(y_tr.sum())} duplicates)")

    idx_va, C_va, T_va = partition_candidates(samples, F, cfg, "val")
    s, b = candidate_stats("val", samples, idx_va, C_va, T_va)
    stats.append(s)
    by_type += b
    tab_va = pairs.pair_table(samples, C_va)
    kv = (tab_va.y != pairs.AMBIGUOUS).values
    X_va, y_va = pairs.pair_features(F, C_va[kv]), tab_va.y.values[kv]
    t_shared = time.perf_counter() - t0

    t0 = time.perf_counter()
    (tau, f1_tau), sweep_tau = detectors.select_tau(X_va, y_va, dcfg["tau_max"])
    t_base = time.perf_counter() - t0
    t0 = time.perf_counter()
    pipe = detectors.fit_lr(X_tr, y_tr, dcfg)
    (thr, f1_thr), sweep_thr = detectors.select_threshold(pipe.predict_proba(X_va)[:, 1], y_va,
                                                          detectors.threshold_grid(dcfg))
    t_lr = time.perf_counter() - t0
    write_csv(pd.DataFrame(sweep_tau, columns=["tau", "val_f1"]), "results/diagnostics/val_sweep_baseline.csv")
    write_csv(pd.DataFrame(sweep_thr, columns=["threshold", "val_f1"]), "results/diagnostics/val_sweep_lr.csv")

    os.makedirs(abspath("results/models"), exist_ok=True)
    models = {"baseline_phash": {"kind": "phash_threshold", "tau": int(tau)},
              "lr": {"kind": "logreg", "pipeline": pipe, "threshold": float(thr),
                     "features": list(pairs.PAIR_FEATURES)}}
    frozen = []
    for name, m in models.items():
        path = f"results/models/detector_{name}.joblib"
        frozen.append({"detector": name, "file": path, "sha256": detectors.freeze(m, abspath(path)),
                       "selected_on": "val F1", "parameter": "tau" if name == "baseline_phash" else "threshold",
                       "value": m.get("tau", m.get("threshold")), "val_f1": f1_tau if name == "baseline_phash"
                       else f1_thr})
    frozen = pd.DataFrame(frozen)
    write_csv(frozen, "results/diagnostics/frozen_detectors.csv")
    val_rows = []
    for name, m in models.items():
        pred, score = detectors.scores(m, X_va)
        val_rows.append({"detector": name, **detectors.pair_metrics(y_va, pred, score)})
    write_csv(pd.DataFrame(val_rows), "results/diagnostics/detector_val_metrics.csv")
    log(f"frozen: baseline tau={tau} (val F1 {f1_tau:.4f}); LR threshold={thr:.2f} (val F1 {f1_thr:.4f})")
    fit_time = {"baseline_phash": t_shared + t_base, "lr": t_shared + t_lr}
    return frozen, fit_time, stats, by_type


def evaluate_test_once(samples, F, cfg, frozen, fit_time, stats, by_type):
    """The only place the detector test partition is touched, after freezing."""
    N = len(samples)
    models = {r.detector: detectors.load_frozen(abspath(r.file), r.sha256) for r in frozen.itertuples()}
    t0 = time.perf_counter()
    idx_te, C_te, T_te = partition_candidates(samples, F, cfg, "test")
    s, b = candidate_stats("test", samples, idx_te, C_te, T_te)
    stats.append(s)
    by_type += b
    tab = pairs.pair_table(samples, C_te)
    X = pairs.pair_features(F, C_te)
    t_shared = time.perf_counter() - t0
    write_csv(pd.DataFrame(stats), "results/diagnostics/candidate_retrieval.csv")
    write_csv(pd.DataFrame(by_type), "results/diagnostics/candidate_recall_by_variant.csv")

    keep = (tab.y != pairs.AMBIGUOUS).values
    amb = (tab.y == pairs.AMBIGUOUS).values
    ttab = pairs.pair_table(samples, T_te)
    in_c = np.isin(pair_keys(T_te, N), pair_keys(C_te, N))
    pos_in_c = {k: v for k, v in zip(pair_keys(C_te, N), range(len(C_te)))}
    runs, recall_rows, amb_rows, coef_rows = [], [], [], []
    for name, m in models.items():
        t0 = time.perf_counter()
        pred, score = detectors.scores(m, X)
        met = detectors.pair_metrics(tab.y.values[keep], pred[keep], score[keep])
        runs.append(run_row(detector=name, classifier="none", split_type="detector_test", seed=cfg["seed"],
                            runtime_s=fit_time[name] + t_shared + time.perf_counter() - t0, **met))
        # Recall per variant type: end-to-end counts true pairs never retrieved as misses.
        flagged = np.zeros(len(T_te), dtype=bool)
        flagged[in_c] = pred[[pos_in_c[k] for k in pair_keys(T_te[in_c], N)]]
        for t in sorted(ttab.pair_type.unique()):
            msk = (ttab.pair_type == t).values
            recall_rows.append({"detector": name, "pair_type": t, "true_pairs": int(msk.sum()),
                                "candidate_recall": in_c[msk].mean(),
                                "recall_on_candidates": flagged[msk & in_c].mean(),
                                "end_to_end_recall": flagged[msk].mean()})
        for subset, msk in (("all_ambiguous", amb), ("same_clip", amb & tab.same_clip.values),
                            ("same_object_other_clip", amb & ~tab.same_clip.values)):
            amb_rows.append({"detector": name, "subset": subset, "pairs": int(msk.sum()),
                             "linked": int(pred[msk].sum()), "link_rate": pred[msk].mean() if msk.any() else np.nan})
    lr = models["lr"]["pipeline"]
    scaler, clf = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    for f, c, mu, sd in zip(pairs.PAIR_FEATURES, clf.coef_[0], scaler.mean_, scaler.scale_):
        coef_rows.append({"feature": f, "coef_standardised": c, "train_mean": mu, "train_std": sd})
    coef_rows.append({"feature": "intercept", "coef_standardised": clf.intercept_[0]})
    write_csv(pd.DataFrame(runs, columns=RUN_COLUMNS), "results/detector_runs.csv")
    write_csv(pd.DataFrame(recall_rows), "results/diagnostics/detector_test_recall_by_variant.csv")
    write_csv(pd.DataFrame(amb_rows), "results/diagnostics/detector_test_ambiguous.csv")
    write_csv(pd.DataFrame(coef_rows), "results/diagnostics/lr_coefficients.csv")
    for r in runs:
        log(f"TEST {r['detector']}: P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f} "
            f"AP={r['average_precision']:.4f}")
    return models


# ---------------------------------------------------------------- grouping
def build_auditor_groups(samples, F, cfg, lr_model):
    idx = np.flatnonzero((samples["variant_type"] == "original").values)
    C = pairs.candidate_pairs(F, idx, cfg["detector"]["k_neighbours"])
    pred, _ = detectors.scores(lr_model, pairs.pair_features(F, C))
    pos = {g: k for k, g in enumerate(idx)}
    edges = [(pos[a], pos[b]) for a, b in C[pred]]
    groups = grouping.connected_components(len(idx), edges)
    o = samples.iloc[idx]
    st = grouping.group_stats(groups, o["true_group_id"].values, o["clip_id"].values, o["label"].values)
    E = C[pred]
    tab = pairs.pair_table(samples, E)
    same_obj = samples["true_group_id"].values[E[:, 0]] == samples["true_group_id"].values[E[:, 1]]
    session = data.frame_meta(samples)["session"].values
    same_sess = session[E[:, 0]] == session[E[:, 1]]
    big = groups == np.bincount(groups).argmax()
    n = len(idx)
    st.update({"n_images": n, "all_pairs": n * (n - 1) // 2, "candidates": len(C), "edges": int(pred.sum()),
               "edges_same_clip": int(tab.same_clip.sum()),
               "edges_same_object_other_clip": int((same_obj & ~tab.same_clip.values).sum()),
               "edges_different_object": int((~same_obj).sum()),
               "edges_different_object_same_session": int((~same_obj & same_sess).sum()),
               "largest_group_sessions": int(len(set(session[idx][big]))),
               "largest_group_objects": int(len(set(o["true_group_id"].values[big]))),
               "largest_group_categories": int(len(set(o["label"].values[big])))})
    write_csv(pd.DataFrame({"sample_id": o["sample_id"].values, "auditor_group": groups}),
              "data/derived/auditor_groups.csv")
    out = pd.DataFrame([{"metric": k, "value": v} for k, v in st.items()])
    out["note"] = "corpus diagnostic: all 6,000 originals, including detector-training objects"
    write_csv(out, "results/diagnostics/grouping.csv")
    log(f"grouping: {st['n_groups']} groups, ARI obj {st['ari_vs_object']:.4f}, ARI clip {st['ari_vs_clip']:.4f}, "
        f"{st['n_mixed_object_groups']} mixed-object groups, largest {st['largest_group']}")
    return groups


# ---------------------------------------------------------------- classification
def split_comparison(samples, F, cfg, groups):
    ccfg = cfg["classify"]
    idx = np.flatnonzero((samples["variant_type"] == "original").values)
    orig = samples.iloc[idx].reset_index(drop=True)
    X, y = features.classifier_matrix(F, idx), orig["label"].values
    obj, clip = orig["true_group_id"].values, orig["clip_id"].values
    jobs, keys, split_rows = [], [], []
    for seed in ccfg["seeds"]:
        for split in report_figs.SPLITS:
            tr, te = classify.split_indices(split, orig, seed, cfg, auditor_groups=groups)
            assert not set(tr) & set(te) and len(tr) + len(te) == len(orig)
            if split == "reference_group":
                assert not set(obj[tr]) & set(obj[te])
            if split == "auditor_group":
                assert not set(groups[tr]) & set(groups[te])
            split_rows.append({"split_type": split, "seed": seed, "n_train": len(tr), "n_test": len(te),
                               "test_frac": len(te) / len(orig),
                               "min_test_per_class": int(np.bincount(y[te], minlength=10).min()),
                               "max_test_per_class": int(np.bincount(y[te], minlength=10).max()),
                               "test_with_same_clip_in_train": np.isin(clip[te], clip[tr]).mean(),
                               "test_with_same_object_in_train": np.isin(obj[te], obj[tr]).mean()})
            for clf in classify.CLASSIFIERS:
                jobs.append((clf, seed, tr, te))
                keys.append((split, len(split_rows) - 1))
    runs = []
    for (clf, seed, _, _), (split, k), (met, conv) in zip(jobs, keys, classify.run_fits(jobs, ccfg, X, y)):
        runs.append(run_row(detector="lr_frozen" if split == "auditor_group" else "none",
                            classifier=clf, split_type=split, seed=seed, **met))
        split_rows[k][f"{clf}_converged"] = conv
        log(f"split {split:15s} seed {seed:4d} {clf:13s} acc={met['accuracy']:.4f} "
            f"mF1={met['macro_f1']:.4f}{'' if conv else ' (NOT CONVERGED)'}")
    runs = pd.DataFrame(runs, columns=RUN_COLUMNS)
    write_csv(runs, "results/split_comparison_runs.csv")
    write_csv(pd.DataFrame(split_rows), "results/diagnostics/split_sizes_and_overlap.csv")
    summary = report_figs.summarise(runs, ["classifier", "split_type"])
    write_csv(summary, "results/diagnostics/split_summary.csv")
    gaps = []
    for clf in classify.CLASSIFIERS:
        acc = summary[summary.classifier == clf].set_index("split_type")["acc_mean"]
        delta = acc["random"] - acc["reference_group"]
        g = (acc["random"] - acc["auditor_group"]) / delta if delta != 0 else np.nan
        gaps.append({"classifier": clf, "acc_random": acc["random"], "acc_reference": acc["reference_group"],
                     "acc_auditor": acc["auditor_group"], "delta_pp": 100 * delta, "gap_closure_G": g,
                     "status": "unstable" if abs(100 * delta) < ccfg["unstable_delta_pp"] else "ok"})
    write_csv(pd.DataFrame(gaps), "results/diagnostics/split_gaps.csv")
    return summary


def fixed_test_control(samples, F, cfg):
    ccfg, jobs, keys, size_rows = cfg["classify"], [], [], []
    X_all, y_all = features.classifier_matrix(F), samples["label"].values
    obj = samples["true_group_id"].values
    for seed in ccfg["seeds"]:
        sets = classify.fixed_test_sets(samples, seed, cfg)
        te = sets["test"]
        for cond in ["clean", "synthetic_leak", "burst_leak"]:
            tr = np.concatenate([sets["shared"], sets[cond]])
            counts = np.bincount(y_all[tr], minlength=10)
            assert len(tr) == 3600 and (counts == 360).all() and len(te) == 600
            assert (np.bincount(y_all[te], minlength=10) == 60).all()
            size_rows.append({"seed": seed, "condition": cond, "n_train": len(tr), "n_test": len(te),
                              "train_rows_from_test_objects": int(np.isin(obj[tr], obj[te]).sum())})
            for clf in classify.CLASSIFIERS:
                jobs.append((clf, seed, tr, te))
                keys.append((cond, len(size_rows) - 1))
    runs = []
    for (clf, seed, _, _), (cond, k), (met, conv) in zip(jobs, keys, classify.run_fits(jobs, ccfg, X_all, y_all)):
        runs.append(run_row(detector="none", classifier=clf, split_type=f"fixed_test_{cond}", seed=seed, **met))
        size_rows[k][f"{clf}_converged"] = conv
        log(f"fixed {cond:15s} seed {seed:4d} {clf:13s} acc={met['accuracy']:.4f}"
            f"{'' if conv else ' (NOT CONVERGED)'}")
    runs = pd.DataFrame(runs, columns=RUN_COLUMNS)
    write_csv(runs, "results/fixed_test_runs.csv")
    write_csv(pd.DataFrame(size_rows), "results/diagnostics/fixed_test_sets.csv")
    r = runs.assign(condition=runs.split_type.str.replace("fixed_test_", "", regex=False))
    clean = r[r.condition == "clean"].set_index(["classifier", "seed"])["accuracy"]
    r["change_vs_clean_pp"] = 100 * (r["accuracy"].values - clean.loc[list(zip(r.classifier, r.seed))].values)
    summary = report_figs.summarise(r, ["classifier", "condition"])
    ch = r.groupby(["classifier", "condition"], sort=False)["change_vs_clean_pp"].agg(["mean", "std"])
    summary = summary.merge(ch.rename(columns={"mean": "change_vs_clean_pp_mean", "std": "change_vs_clean_pp_std"}),
                            left_on=["classifier", "condition"], right_index=True)
    write_csv(summary, "results/diagnostics/fixed_test_summary.csv")
    return summary


# ---------------------------------------------------------------- manifest
def file_sha(path, drop_runtime=False):
    if drop_runtime:
        df = pd.read_csv(path)
        if "runtime_s" not in df.columns:
            return ""
        buf = io.StringIO()
        df.drop(columns="runtime_s").to_csv(buf, index=False, lineterminator="\n")
        return hashlib.sha256(buf.getvalue().encode()).hexdigest()
    return detectors.sha256(path)


def write_manifest():
    rows = []
    targets = ["data/samples_originals.csv", "data/samples_variants.csv", "data/derived/auditor_groups.csv"]
    for d, _, files in os.walk(abspath("results")):
        targets += [os.path.relpath(os.path.join(d, f), abspath("")).replace("\\", "/") for f in files]
    for rel in sorted(set(targets) - {"results/manifest_sha256.csv"}):
        rows.append({"file": rel, "sha256": file_sha(abspath(rel)),
                     "sha256_without_runtime_s": file_sha(abspath(rel), True) if rel.endswith(".csv") else ""})
    write_csv(pd.DataFrame(rows), "results/manifest_sha256.csv")


def main():
    cfg = load_config()
    for rel in ("data/derived", "results", "figures"):
        shutil.rmtree(abspath(rel), ignore_errors=True)
    for rel in ("results/diagnostics", "figures"):
        os.makedirs(abspath(rel), exist_ok=True)

    originals, samples = build_samples(cfg)
    F = features.compute_features(samples, cfg)
    assert F["hog"].shape[1] == 1764 and F["hist"].shape[1] == 256
    log(f"features: {len(samples)} images; HOG {F['hog'].shape[1]}-d, HSV hist {F['hist'].shape[1]}-d")

    frozen, fit_time, stats, by_type = fit_and_freeze(samples, F, cfg)
    models = evaluate_test_once(samples, F, cfg, frozen, fit_time, stats, by_type)
    groups = build_auditor_groups(samples, F, cfg, models["lr"])
    split_summary = split_comparison(samples, F, cfg, groups)
    fixed_summary = fixed_test_control(samples, F, cfg)

    report_figs.split_comparison_figure(split_summary, abspath("figures/split_comparison.png"))
    det = pd.read_csv(abspath("results/detector_runs.csv"))
    with open(abspath("results/results_table.md"), "w", newline="\n", encoding="utf-8") as f:
        f.write(report_figs.results_table(det, pd.read_csv(abspath("results/diagnostics/split_summary.csv")),
                                          pd.read_csv(abspath("results/diagnostics/fixed_test_summary.csv"))))
    write_manifest()
    log("done")


if __name__ == "__main__":
    main()
