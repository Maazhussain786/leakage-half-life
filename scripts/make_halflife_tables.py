"""Paper tables for "Copies Are Not Neighbours", generated only from results/halflife/*.csv.

    .venv/Scripts/python scripts/make_halflife_tables.py     -> results/halflife/paper_tables.md
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import halflife  # noqa: E402
from src.config import abspath, load_config  # noqa: E402

RES = "results/halflife"
DET_NAME = {"lr_synthetic": "LR trained on copies", "lr_natural": "LR trained on neighbours",
            "lr_both": "LR trained on both", "phash_synthetic_tau": "pHash, tau tuned on copies",
            "phash_natural_tau": "pHash, tau tuned on neighbours", "midterm_lr": "Midterm LR (frozen)",
            "midterm_phash_tau8": "Midterm pHash, tau = 8 (frozen)"}
COND_NAME = {"clean": "clean (other objects)", "synthetic_easy": "easy edited copies (0 s)",
             "synthetic_hard": "hard edited copies (0 s)", "other_session": "same object, other session"}


def read(name):
    return pd.read_csv(abspath(f"{RES}/{name}"))


def cond_name(c):
    return COND_NAME.get(c, f"same clip, buffer {halflife.condition_dt(c):g} s" if c.startswith("gap_") else c)


def pct(x):
    return f"{100 * x:.1f}"


def rq1():
    t = read("rq1_transfer.csv").set_index(["detector", "test_positives"])
    out = ["**Table A (RQ1). Pair detectors scored on edited-copy pairs and on neighbouring-frame pairs "
           "(0.5 s) of the 10 detector-test objects.** AP with 95% bootstrap CI; recall and precision at "
           "each detector's own validation-chosen operating point. Same negatives in both columns.", "",
           "| Detector | AP copies | AP neighbours | Recall copies | Recall neighbours | "
           "Precision copies | Precision neighbours |", "|---|---|---|---|---|---|---|"]
    for d in ["lr_synthetic", "lr_natural", "lr_both", "phash_synthetic_tau", "phash_natural_tau", "midterm_lr"]:
        s, n = t.loc[(d, "synthetic")], t.loc[(d, "natural")]
        out.append(f"| {DET_NAME[d]} | {pct(s.average_precision)} [{pct(s.ap_ci_low)}, {pct(s.ap_ci_high)}] | "
                   f"{pct(n.average_precision)} [{pct(n.ap_ci_low)}, {pct(n.ap_ci_high)}] | {pct(s.recall)} | "
                   f"{pct(n.recall)} | {pct(s.precision)} | {pct(n.precision)} |")
    cr = read("rq1_candidate_recall.csv").set_index("positives")["retrieved_by_knn"]
    out += ["", f"k-NN retrieval proposes {pct(cr['synthetic'])}% of copy pairs and {pct(cr['natural'])}% of "
            "neighbour pairs as candidates (test partition, k = 10)."]
    return out


def rq2(cfg):
    s = read("rq2_rq3_summary.csv")
    s = s[s.auditor == "none"].set_index(["classifier", "condition"])
    out = ["**Table B (RQ2). Fixed test set (5 frames at one end of 3 clips per held-out object); each training "
           "set adds one block of 5 frames per test clip.** "
           f"Mean over {len(cfg['halflife']['seeds'])} seeds; inflation = accuracy minus clean accuracy, "
           "95% clip-level bootstrap CI.", "",
           "| Leaked block | RF accuracy | RF inflation (pp) | SVM accuracy | SVM inflation (pp) |",
           "|---|---|---|---|---|"]
    for c in ["clean"] + halflife.leak_conditions(cfg):
        cells = []
        for clf in ("random_forest", "linear_svm"):
            r = s.loc[(clf, c)]
            infl = "--" if c == "clean" else (f"{r.inflation_pp:+.1f} [{r.inflation_ci_low:+.1f}, "
                                              f"{r.inflation_ci_high:+.1f}]")
            cells += [f"{pct(r.acc_mean)} +/- {pct(r.acc_std)}", infl]
        out.append(f"| {cond_name(c)} | " + " | ".join(cells) + " |")
    f = read("rq2_halflife_fit.csv").set_index("classifier")
    out += ["", "Decay fit, inflation(t) = c + a * 2^(-t/h), on the five same-clip buffers:", "",
            "| Classifier | floor c (pp) | decaying part a (pp) | half-life h (s) | R^2 |", "|---|---|---|---|---|"]
    for clf in ("random_forest", "linear_svm"):
        r = f.loc[clf]
        out.append(f"| {clf} | {r.floor_c_pp:.1f} [{r.floor_ci_low:.1f}, {r.floor_ci_high:.1f}] | "
                   f"{r.decaying_part_a_pp:.1f} [{r.a_ci_low:.1f}, {r.a_ci_high:.1f}] | "
                   f"{r.half_life_s:.2f} [{r.half_life_ci_low:.2f}, {r.half_life_ci_high:.2f}] | {r.r2:.2f} |")
    return out


def rq3(cfg, clf="random_forest"):
    s = read("rq2_rq3_summary.csv")
    s = s[s.classifier == clf].set_index(["condition", "auditor"])
    h = read("rq3_harm_vs_detection.csv")
    h = h[h.classifier == clf].set_index(["condition", "auditor"])
    fl = read("rq3_flags.csv").set_index(["detector", "condition"])
    auds = ["midterm_phash_tau8", "midterm_lr", "lr_natural"]
    out = [f"**Table C (RQ3, {clf}). Inflation left after an auditor, comparing every leaked frame with every "
           "test frame, replaces each leaked frame it links to any test frame by a clean frame; in brackets, the "
           "share of leaked frames it replaced.**", "",
           "| Leaked block | no cleaning | " + " | ".join(DET_NAME[a] for a in auds) + " |",
           "|---|---|" + "---|" * len(auds)]
    for c in halflife.leak_conditions(cfg):
        cells = [f"{s.loc[(c, 'none'), 'inflation_pp']:+.1f}"]
        cells += [f"{s.loc[(c, a), 'inflation_pp']:+.1f} ({pct(fl.loc[(a, c), 'leaked_flagged_rate'])}%)"
                  for a in auds]
        out.append(f"| {cond_name(c)} | " + " | ".join(cells) + " |")
    out += ["", f"**Table D (RQ3, {clf}). Harmful leaks (test frame wrong with the clean set, right with the "
            "leaky set) that the auditor never links to a leaked frame of the same object.**", "",
            "| Leaked block | harmful test frames | " + " | ".join(f"missed by {DET_NAME[a]}" for a in auds) + " |",
            "|---|---|" + "---|" * len(auds)]
    for c in halflife.leak_conditions(cfg):
        n = int(h.loc[(c, auds[0]), "harmful_test_frames"])
        out.append(f"| {cond_name(c)} | {n} | " + " | ".join(
            f"{pct(h.loc[(c, a), 'harmful_missed_frac'])}%" for a in auds) + " |")
    return out


def main():
    cfg = load_config()
    lines = ["# Paper tables (generated by scripts/make_halflife_tables.py; do not edit by hand)", ""]
    for block in (rq1(), rq2(cfg), rq3(cfg)):
        lines += block + [""]
    with open(abspath(f"{RES}/paper_tables.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
