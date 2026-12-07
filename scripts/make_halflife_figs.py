"""Figures for the final paper, drawn only from results/halflife/*.csv and the images.

    .venv/Scripts/python scripts/make_halflife_figs.py      (after run_halflife.py)
"""
import os
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import halflife  # noqa: E402
from src.config import abspath, load_config  # noqa: E402

RES = "results/halflife"
# Light-mode reference palette (validated order); text never wears a series colour.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
CLF_COLOUR = {"random_forest": BLUE, "linear_svm": ORANGE}
CLF_NAME = {"random_forest": "Random forest", "linear_svm": "Linear SVM"}
COND_LABEL = {"synthetic_easy": "easy\ncopy", "synthetic_hard": "hard\ncopy", "other_session": "other\nsession"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8,
    "axes.edgecolor": GRID, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "legend.fontsize": 7, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def read(name):
    return pd.read_csv(abspath(f"{RES}/{name}"))


def cond_label(c):
    return COND_LABEL.get(c, f"{halflife.condition_dt(c):g} s" if c.startswith("gap_") else c)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- example strip
def examples_figure(cfg, out, seed=42, sample=None):
    """The test frame at the inner edge of its block next to the nearest leaked frame of
    every condition (for this frame the gap equals the condition's buffer)."""
    slots = read("rq2_test_slots.csv")
    s = slots[slots.seed == seed]
    row = s[s.test == sample].iloc[0] if sample else s[(s.category == 4) & (s.edge == 0)].iloc[0]
    samples = pd.concat([pd.read_csv(abspath("data/samples_originals.csv")),
                         pd.read_csv(abspath("data/samples_variants.csv"))]).set_index("sample_id")
    conds = ["test"] + halflife.leak_conditions(cfg)
    fig, axes = plt.subplots(1, len(conds), figsize=(7.16, 1.15))
    for ax, c in zip(axes, conds):
        img = cv2.cvtColor(cv2.imread(abspath(samples.at[row[c], "payload"])), cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(c == "test")
            sp.set_color(INK)
            sp.set_linewidth(1.5)
        if c == "test":
            title = "test frame"
        elif c.startswith("gap_"):
            title = f"+{halflife.condition_dt(c):g} s"
        else:
            title = cond_label(c).replace("\n", " ")
        ax.set_title(title, fontsize=7.5, fontweight="bold" if c == "test" else "normal", pad=3)
    fig.subplots_adjust(wspace=0.06)
    fig.savefig(out)
    plt.close(fig)
    return row["test"]


# ---------------------------------------------------------------- RQ2 curve
def curve_figure(cfg, out):
    """Inflation vs time gap, one panel per classifier, with the fitted half-life curve."""
    summ = read("rq2_rq3_summary.csv")
    summ = summ[summ.auditor == "none"].set_index(["classifier", "condition"])
    fit = read("rq2_halflife_fit.csv").set_index("classifier")
    gaps = [halflife.gap_name(g) for g in cfg["halflife"]["gaps_s"]]
    t_max = max(cfg["halflife"]["gaps_s"])
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.35), sharey=True)
    for ax, clf in zip(axes, ["random_forest", "linear_svm"]):
        style(ax)
        col = CLF_COLOUR[clf]
        # Square-root x axis (sign-safe) spreads the short gaps where the decay happens.
        ax.set_xscale("function", functions=(lambda x: np.sign(x) * np.sqrt(np.abs(x)),
                                             lambda x: np.sign(x) * np.square(x)))
        ax.axhline(0, color=INK2, lw=0.8, zorder=1)
        # Fitted curve: solid over the measured range, faint where it extrapolates to 0 s.
        c, a, h = fit.loc[clf, ["floor_c_pp", "decaying_part_a_pp", "half_life_s"]]
        tt = np.linspace(0, t_max, 400)
        ax.plot(tt[tt <= 0.5], halflife.decay(tt[tt <= 0.5], c, a, h), color=col, lw=2, alpha=0.35,
                solid_capstyle="round", zorder=2)
        ax.plot(tt[tt >= 0.5], halflife.decay(tt[tt >= 0.5], c, a, h), color=col, lw=2,
                solid_capstyle="round", zorder=2)
        # Measured neighbour gaps with clip-bootstrap 95% CIs.
        g = summ.loc[[(clf, x) for x in gaps]]
        t = g["dt_s"].values
        ax.errorbar(t, g["inflation_pp"], yerr=[g["inflation_pp"] - g["inflation_ci_low"],
                                                g["inflation_ci_high"] - g["inflation_pp"]],
                    fmt="o", ms=5.5, color=col, mec="white", mew=1.2, elinewidth=1, capsize=0, zorder=3)
        # Reference points: edited copies at gap 0, another session as a floor line.
        for cond, mk, dy in (("synthetic_easy", "D", 0), ("synthetic_hard", "s", 0)):
            r = summ.loc[(clf, cond)]
            ax.errorbar([0], [r.inflation_pp], yerr=[[r.inflation_pp - r.inflation_ci_low],
                                                     [r.inflation_ci_high - r.inflation_pp]],
                        fmt=mk, ms=5, color=INK2, mec="white", mew=1.2, elinewidth=1, capsize=0, zorder=3)
            ax.annotate(cond_label(cond).replace("\n", " "), (0, r.inflation_pp), xytext=(6, dy),
                        textcoords="offset points", va="center", fontsize=6.5, color=INK2)
        os_pp = summ.loc[(clf, "other_session"), "inflation_pp"]
        ax.axhline(os_pp, color=INK2, lw=0.8, zorder=1)
        ax.annotate("same object, other session", (0.6, os_pp), xytext=(0, 2), textcoords="offset points",
                    ha="left", va="bottom", fontsize=6.5, color=INK2)
        f = fit.loc[clf]
        ax.text(0.98, 0.95, f"half-life {f.half_life_s:.1f} s\n95% CI [{f.half_life_ci_low:.1f}, "
                f"{f.half_life_ci_high:.1f}]", transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color=INK)
        ax.set_xticks([0, 0.5, 1, 2.5, 5, 10])
        ax.set_xticklabels(["0", "0.5", "1", "2.5", "5", "10"])
        ax.set_xlim(-0.04, t_max * 1.08)
        ax.set_title(CLF_NAME[clf], loc="left")
        ax.set_xlabel("buffer between test block and nearest leaked frame (s)")
    axes[0].set_ylabel("accuracy inflation over clean (pp)")
    fig.subplots_adjust(wspace=0.08)
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- RQ3 audit
AUDITORS = [("midterm_phash_tau8", "pHash, τ = 8", BLUE, "s"),
            ("midterm_lr", "LR trained on copies", ORANGE, "D"),
            ("lr_natural", "LR trained on neighbours", AQUA, "o")]


def audit_figure(cfg, out, clf="random_forest"):
    """(a) detection of edited copies, (b) detection of same-clip frames by exact gap,
    (c) inflation left after each auditor's cleaning."""
    det = read("rq3_pair_detection.csv")
    summ = read("rq2_rq3_summary.csv")
    summ = summ[summ.classifier == clf]
    conds = halflife.leak_conditions(cfg)
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.45), gridspec_kw={"width_ratios": [0.55, 1.5, 1.75]})
    a1, a2, a3 = axes
    for ax in axes:
        style(ax)
    for k, (name, lab, col, mk) in enumerate(AUDITORS):
        d = det[det.detector == name].set_index("kind")
        x = np.array([0, 1]) + (k - 1) * 0.18
        a1.plot(x, [100 * d.at["copy_easy", "flag_rate"], 100 * d.at["copy_hard", "flag_rate"]], mk, ms=5.5,
                color=col, mec="white", mew=1.2, label=lab, zorder=3)
        g = det[(det.detector == name) & (det.kind == "same_clip") & (det.gap_s <= 10)].sort_values("gap_s")
        a2.plot(g.gap_s, 100 * g.flag_rate, color=col, lw=2, solid_capstyle="round", zorder=2)
        a2.plot(g.gap_s.iloc[:1], 100 * g.flag_rate.iloc[:1], mk, ms=5.5, color=col, mec="white", mew=1.2,
                zorder=3)
        c = summ[summ.auditor == name].set_index("condition").loc[conds]
        a3.plot(range(len(conds)), c.inflation_pp, color=col, lw=2, marker=mk, ms=5, mec="white", mew=1.2,
                zorder=3)
    base = summ[summ.auditor == "none"].set_index("condition").loc[conds]
    a3.plot(range(len(conds)), base.inflation_pp, color=INK2, lw=2, marker="o", ms=5, mec="white", mew=1.2,
            zorder=2, label="no cleaning")
    a3.annotate("no cleaning", (0, base.inflation_pp.iloc[0]), xytext=(5, 0), textcoords="offset points",
                va="center", fontsize=6.5, color=INK2)
    a1.set_xticks([0, 1])
    a1.set_xticklabels(["easy\ncopy", "hard\ncopy"])
    a1.set_xlim(-0.5, 1.5)
    a1.set_ylim(-3, 103)
    a1.set_ylabel("pairs flagged as duplicates (%)")
    a1.set_title("(a) edited copies", loc="left")
    a2.set_ylim(-3, 103)
    a2.set_yticklabels([])
    a2.set_xlabel("time gap between the two frames (s)")
    a2.set_title("(b) frames of the same clip", loc="left")
    a3.set_xticks(range(len(conds)))
    a3.set_xticklabels([cond_label(c) if not c.startswith("gap_") else f"{halflife.condition_dt(c):g}"
                        for c in conds], fontsize=6.5)
    a3.axhline(0, color=INK2, lw=0.8, zorder=1)
    a3.set_ylabel("inflation left (pp)")
    a3.set_xlabel("leaked block (buffer in s)")
    a3.set_title(f"(c) after cleaning ({CLF_NAME[clf]})", loc="left")
    fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08),
               handletextpad=0.3, columnspacing=1.5)
    fig.subplots_adjust(wspace=0.3)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    cfg = load_config()
    os.makedirs(abspath("figures"), exist_ok=True)
    print("example test frame:", examples_figure(cfg, abspath("figures/hl_examples.png")))
    curve_figure(cfg, abspath("figures/hl_curve.png"))
    audit_figure(cfg, abspath("figures/hl_audit.png"))
