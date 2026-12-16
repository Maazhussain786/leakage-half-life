"""Print the compact results table for the report, read from the saved CSVs.

    python scripts/make_report_table.py > report/results_table_compact.md
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def pct(v):
    return f"{100 * v:.1f}"


def main():
    det = pd.read_csv(os.path.join(R, "detector_runs.csv")).set_index("detector")
    split = pd.read_csv(os.path.join(R, "diagnostics", "split_summary.csv")).set_index(["classifier", "split_type"])
    fixed = pd.read_csv(os.path.join(R, "diagnostics", "fixed_test_summary.csv")).set_index(["classifier", "condition"])
    clfs = ["linear_svm", "random_forest"]

    def prfa(d):
        r = det.loc[d]
        return " / ".join(pct(r[m]) for m in ("precision", "recall", "f1", "average_precision"))

    out = ["| Experiment | Setting | Metric (%) | pHash baseline | Logistic regression |",
           "|---|---|---|---|---|",
           f"| Duplicate detector | Test candidate pairs | P / R / F1 / AP | {prfa('baseline_phash')} | {prfa('lr')} |",
           "| | | | **Linear SVM** | **Random Forest** |"]
    names = {"random": "Random", "reference_group": "Reference group", "auditor_group": "Auditor group"}
    for k, (s, label) in enumerate(names.items()):
        cells = [f"{pct(split.loc[(c, s), 'acc_mean'])} ± {pct(split.loc[(c, s), 'acc_std'])} / "
                 f"{pct(split.loc[(c, s), 'f1_mean'])} ± {pct(split.loc[(c, s), 'f1_std'])}" for c in clfs]
        out.append(f"| {'Split comparison' if k == 0 else ''} | {label} | Acc / macro-F1 | {cells[0]} | {cells[1]} |")
    conds = {"clean": "Clean", "synthetic_leak": "Synthetic leak", "burst_leak": "Burst leak"}
    for k, (c_, label) in enumerate(conds.items()):
        cells = []
        for c in clfs:
            r = fixed.loc[(c, c_)]
            change = "" if c_ == "clean" else f" ({r['change_vs_clean_pp_mean']:+.1f} pp)"
            cells.append(f"{pct(r['acc_mean'])} ± {pct(r['acc_std'])}{change}")
        out.append(f"| {'Fixed test (600 frames)' if k == 0 else ''} | {label} | Acc | {cells[0]} | {cells[1]} |")
    out = [line.replace("|  |", "| |") for line in out]       # empty first cells
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
