"""Figure and results table for the report, built only from saved result CSVs."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPLITS = ["random", "reference_group", "auditor_group"]
SPLIT_LABELS = {"random": "Random", "reference_group": "Reference group", "auditor_group": "Auditor group"}
CLF_LABELS = {"linear_svm": "Linear SVM", "random_forest": "Random Forest"}
# Categorical slots 1-3 of the validated reference palette (all-pairs CVD safe).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def split_comparison_figure(summary, path):
    """Grouped bars: mean test accuracy +/- std over seeds, per classifier and split."""
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 2.15), dpi=300)
    clfs = list(CLF_LABELS)
    width, gap = 0.25, 0.02
    x = np.arange(len(clfs))
    for k, split in enumerate(SPLITS):
        s = summary[summary["split_type"] == split].set_index("classifier").loc[clfs]
        pos = x + (k - 1) * (width + gap)
        ax.bar(pos, s["acc_mean"] * 100, width, color=COLORS[k], label=SPLIT_LABELS[split], zorder=2)
        ax.errorbar(pos, s["acc_mean"] * 100, yerr=s["acc_std"] * 100, fmt="none",
                    ecolor=INK2, elinewidth=0.8, capsize=2, capthick=0.8, zorder=3)
        for p, m, sd in zip(pos, s["acc_mean"] * 100, s["acc_std"] * 100):
            ax.text(p, m + sd + 1.5, f"{m:.1f}", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_xticks(x, [CLF_LABELS[c] for c in clfs], color=INK)
    ax.set_ylabel("Test accuracy (%)", color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, length=2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False,
              fontsize=6.5, handlelength=1.0, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def results_table(det_runs, split_summary, fixed_summary):
    """The single results table of the report section, as Markdown."""
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    lines = ["| Experiment | Setting | Metric(s) | Value |", "|---|---|---|---|"]
    names = {"baseline_phash": "pHash threshold (baseline)", "lr": "Logistic regression"}
    for r in det_runs.itertuples():
        lines.append(f"| Detector, test pairs | {names.get(r.detector, r.detector)} | P / R / F1 / AP (%) | "
                     f"{pct(r.precision)} / {pct(r.recall)} / {pct(r.f1)} / {pct(r.average_precision)} |")
    for clf in CLF_LABELS:
        for split in SPLITS:
            s = split_summary[(split_summary["classifier"] == clf) & (split_summary["split_type"] == split)].iloc[0]
            lines.append(f"| Split comparison | {CLF_LABELS[clf]}, {SPLIT_LABELS[split].lower()} | "
                         f"Acc / macro-F1 (%) | {pct(s.acc_mean)} ± {pct(s.acc_std)} / "
                         f"{pct(s.f1_mean)} ± {pct(s.f1_std)} |")
    for clf in CLF_LABELS:
        for cond in ["clean", "synthetic_leak", "burst_leak"]:
            s = fixed_summary[(fixed_summary["classifier"] == clf) & (fixed_summary["condition"] == cond)].iloc[0]
            change = "" if cond == "clean" else f" ({s.change_vs_clean_pp_mean:+.1f} pp)"
            lines.append(f"| Fixed test (600 frames) | {CLF_LABELS[clf]}, {cond.replace('_', ' ')} | "
                         f"Acc (%) | {pct(s.acc_mean)} ± {pct(s.acc_std)}{change} |")
    return "\n".join(lines) + "\n"


def summarise(runs, keys):
    g = runs.groupby(keys, sort=False)
    return g.agg(acc_mean=("accuracy", "mean"), acc_std=("accuracy", "std"),
                 f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
                 n_seeds=("seed", "nunique")).reset_index()


def as_frame(rows, columns):
    return pd.DataFrame(rows, columns=columns)
