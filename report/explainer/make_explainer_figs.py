"""Pictures for the plain-language explainer (report/results_explained_simple.pdf).

Photo tiles come from the CORe50 images; every chart is drawn from results/halflife/*.csv.
Run through build_explainer.py, which also writes the PDF.
"""
import os
import sys

import cv2
import imagehash
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402
from skimage import exposure  # noqa: E402
from skimage.feature import hog  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
from src import variants  # noqa: E402
from src.config import abspath  # noqa: E402

FIG = os.path.join(HERE, "figs")
RES = "results/halflife"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2, GRID = "#bdbdb4", "#191919", "#666666", "#e3e3e3"
DET_COLOUR = {"midterm_phash_tau8": BLUE, "midterm_lr": ORANGE, "lr_natural": AQUA}
DET_NAME = {"midterm_phash_tau8": "pHash (standard tool)",
            "midterm_lr": "My midterm detector\n(trained on copies)",
            "lr_natural": "New detector\n(trained on neighbours)"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.titlelocation": "left", "xtick.color": INK2, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})


def read(name):
    return pd.read_csv(abspath(f"{RES}/{name}"))


def style(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="y" if grid_axis == "x" else "x", visible=False)


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ---------------------------------------------------------------- photo tiles
def samples_table():
    return pd.concat([pd.read_csv(abspath("data/samples_originals.csv")),
                      pd.read_csv(abspath("data/samples_variants.csv"))]).set_index("sample_id")


def load_bgr(samples, sid):
    return cv2.imread(abspath(samples.at[sid, "payload"]), cv2.IMREAD_COLOR)


def tile(bgr, name):
    cv2.imwrite(os.path.join(FIG, f"{name}.png"), cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_CUBIC))


def example_row(seed=42):
    """Same test frame as figures/hl_examples.png (a can, inner edge of its test block)."""
    s = read("rq2_test_slots.csv")
    s = s[s.seed == seed]
    return s[(s.category == 4) & (s.edge == 0)].iloc[0]


def make_tiles():
    samples = samples_table()
    row = example_row()
    info = {"test_id": row["test"]}
    for c in ["test", "synthetic_easy", "synthetic_hard", "gap_0.5s", "gap_1s", "gap_2.5s", "gap_5s",
              "gap_10s", "other_session", "clean"]:
        tile(load_bgr(samples, row[c]), f"tile_{c}")
    info["clean_label"] = samples.at[row["clean"], "label_name"]
    info["easy_kind"] = samples.at[row["synthetic_easy"], "variant_type"]
    info["hard_kind"] = samples.at[row["synthetic_hard"], "variant_type"]

    # All six edits on the same test photo, with the same functions as src/variants.py.
    img = load_bgr(samples, row["test"])
    rng = np.random.default_rng(0)
    edits = {"jpeg_q30": variants.jpeg(img, 30), "brightness": variants.brightness(img, 1.2),
             "downup64": variants.downup(img, 64), "crop80": variants.crop_resize(img, 0.8, rng),
             "hflip": cv2.flip(img, 1),
             "blur_jpeg50": variants.jpeg(cv2.GaussianBlur(img, (0, 0), sigmaX=1.5, sigmaY=1.5), 50)}
    for k, v in edits.items():
        tile(v, f"edit_{k}")

    # One photo per category (first object, first session, middle of the video).
    orig = samples[samples.variant_type == "original"].reset_index()
    cats = []
    for lab, g in orig.groupby("label"):
        obj = sorted(g.true_group_id.unique())[0]
        clip = sorted(g[g.true_group_id == obj].clip_id.unique())[0]
        ids = sorted(g[g.clip_id == clip].sample_id)
        tile(load_bgr(samples, ids[len(ids) // 2]), f"cat_{lab}")
        cats.append(g.label_name.iloc[0].replace("_", " "))
    info["categories"] = cats

    # The example object in each of its four sessions.
    obj_rows = orig[orig.true_group_id == samples.at[row["test"], "true_group_id"]]
    sessions = []
    for i, clip in enumerate(sorted(obj_rows.clip_id.unique())):
        ids = sorted(obj_rows[obj_rows.clip_id == clip].sample_id)
        tile(load_bgr(samples, ids[len(ids) // 2]), f"sess_{i}")
        sessions.append(int(clip.split("_s")[1]))
    info["sessions"] = sessions
    return info, samples, row


# ---------------------------------------------------------------- how the computer sees a photo
def hist_colours(bins=(16, 4, 4)):
    h, s, v = np.meshgrid((np.arange(bins[0]) + 0.5) * 180 / bins[0], (np.arange(bins[1]) + 0.5) * 256 / bins[1],
                          (np.arange(bins[2]) + 0.5) * 256 / bins[2], indexing="ij")
    hsv = np.stack([h, s, v], -1).reshape(-1, 1, 3).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).reshape(-1, 3) / 255.0


def phash_grid(bgr):
    return imagehash.phash(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), hash_size=8).hash


def features_figure(samples, row, cfg):
    bgr = load_bgr(samples, row["test"])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    g = cfg["features"]["gray_size"]
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (g, g), interpolation=cv2.INTER_AREA)
    h = cfg["features"]["hog"]
    _, hog_img = hog(gray / 255.0, orientations=h["orientations"], pixels_per_cell=(h["pixels_per_cell"],) * 2,
                     cells_per_block=(h["cells_per_block"],) * 2, block_norm=h["block_norm"], visualize=True)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, cfg["features"]["hsv_bins"], [0, 180, 0, 256, 0, 256]).flatten()
    hist /= hist.sum()

    top = np.argsort(hist)[::-1][:10]
    fig, ax = plt.subplots(1, 4, figsize=(11, 3.2))
    ax[0].imshow(rgb)
    ax[0].set_title("1  The photo")
    ax[1].imshow(exposure.rescale_intensity(hog_img, in_range=(0, hog_img.max() * 0.6)), cmap="gray")
    ax[1].set_title("2  Edges (HOG)")
    ax[1].set_xlabel("which way the edges point", color=INK2)
    ax[2].barh(np.arange(len(top))[::-1], hist[top] * 100, color=hist_colours(cfg["features"]["hsv_bins"])[top],
               edgecolor=GRID, height=0.75)
    ax[2].set_title("3  Colour counts")
    ax[2].set_xlabel(f"% of pixels, top {len(top)} of 256 colour boxes", color=INK2)
    ax[2].set_yticks([])
    ax[2].tick_params(length=0)
    for sname in ("top", "right", "left"):
        ax[2].spines[sname].set_visible(False)
    ax[2].grid(axis="y", visible=False)
    ax[3].imshow(phash_grid(bgr), cmap="Greys_r", vmin=0, vmax=1)
    ax[3].set_title("4  Fingerprint (pHash)")
    ax[3].set_xlabel("64 bits: white = 1, black = 0", color=INK2)
    for a in (ax[0], ax[1], ax[3]):
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
    for a in ax:
        a.set_box_aspect(1)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "fig_features.png")


def phash_bits_figure(samples, row):
    """Fingerprints of the test photo, its easy copy and its 0.5 s neighbour; changed bits in orange."""
    base = phash_grid(load_bgr(samples, row["test"]))
    items = [("Test photo", base, None)]
    out = {}
    for key, title in (("synthetic_easy", "Easy copy"), ("gap_0.5s", "Neighbour 0.5 s away")):
        g = phash_grid(load_bgr(samples, row[key]))
        diff = int((g != base).sum())
        out[key] = diff
        items.append((f"{title}\n{diff} of 64 bits differ", g, g != base))
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.9))
    for a, (title, g, d) in zip(ax, items):
        img = np.where(g[..., None], 1.0, 0.15) * np.ones(3)
        if d is not None:
            img[d] = matplotlib.colors.to_rgb(ORANGE)
        a.imshow(img, interpolation="nearest")
        a.set_title(title, loc="center", fontsize=10.5)
        a.set_xticks(np.arange(-0.5, 8, 1), minor=True)
        a.set_yticks(np.arange(-0.5, 8, 1), minor=True)
        a.grid(which="minor", color="white", linewidth=0.8)
        a.grid(which="major", visible=False)
        a.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    fig.subplots_adjust(wspace=0.25)
    save(fig, "fig_phash_bits.png")
    return out


# ---------------------------------------------------------------- charts from the CSVs
def phash_distance_figure(tau=8):
    sim = read("rq2_pair_similarity.csv")
    clip = sim[sim.kind == "same_clip"].set_index("gap_s")
    rows = [("Easy edited copy", sim.loc[sim.kind == "copy_easy", "phash_dist"].iloc[0], GREY),
            ("Hard edited copy", sim.loc[sim.kind == "copy_hard", "phash_dist"].iloc[0], GREY),
            ("Neighbour 0.5 s away", clip.at[0.5, "phash_dist"], BLUE),
            ("Neighbour 2.5 s away", clip.at[2.5, "phash_dist"], BLUE),
            ("Neighbour 10 s away", clip.at[10.0, "phash_dist"], BLUE),
            ("Same object, other session", sim.loc[sim.kind == "same_object_other_session", "phash_dist"].iloc[0], GREY),
            ("A different object", sim.loc[sim.kind == "different_object", "phash_dist"].iloc[0], GREY)]
    fig, ax = plt.subplots(figsize=(8, 3.3))
    y = np.arange(len(rows))[::-1]
    bits = [r[1] * 64 for r in rows]
    ax.barh(y, bits, color=[r[2] for r in rows], height=0.62)
    for yi, b in zip(y, bits):
        ax.text(b + 0.5, yi, f"{b:.0f} bit" + ("" if round(b) == 1 else "s"), va="center", fontsize=9.5, color=INK)
    ax.axvline(tau, color=INK, lw=1.2, ls="--")
    ax.text(tau + 0.4, len(rows) - 0.35, f"pHash says \"repeat\" only at {tau} bits or fewer (left of this line)",
            fontsize=9, color=INK, va="bottom")
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 38)
    ax.set_ylim(-0.6, len(rows) + 0.2)
    ax.set_xlabel("How many of the 64 fingerprint bits differ from the test photo (average)", color=INK2)
    style(ax)
    save(fig, "fig_phash_dist.png")
    return {r[0]: b for r, b in zip(rows, bits)}


def colour_figure():
    sim = read("rq2_pair_similarity.csv")
    clip = sim[sim.kind == "same_clip"].set_index("gap_s")
    rows = [("Neighbour 0.5 s away", clip.at[0.5, "hist_intersect"], BLUE),
            ("Neighbour 2.5 s away", clip.at[2.5, "hist_intersect"], BLUE),
            ("Neighbour 5 s away", clip.at[5.0, "hist_intersect"], BLUE),
            ("Neighbour 10 s away", clip.at[10.0, "hist_intersect"], BLUE),
            ("Same object, other session", sim.loc[sim.kind == "same_object_other_session", "hist_intersect"].iloc[0], GREY),
            ("A different object", sim.loc[sim.kind == "different_object", "hist_intersect"].iloc[0], GREY)]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62)
    for yi, r in zip(y, rows):
        ax.text(r[1] + 0.01, yi, f"{r[1]:.2f}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Colour overlap with the test photo (0 = no shared colours, 1 = identical colours)", color=INK2)
    style(ax)
    save(fig, "fig_colour.png")
    return {r[0]: r[1] for r in rows}


COND_ORDER = ["clean", "synthetic_easy", "synthetic_hard", "gap_0.5s", "gap_1s", "gap_2.5s", "gap_5s",
              "gap_10s", "other_session"]
COND_TEXT = {"clean": "No leak (honest score)", "synthetic_easy": "Easy edited copies",
             "synthetic_hard": "Hard edited copies", "gap_0.5s": "Neighbours 0.5 s away",
             "gap_1s": "Neighbours 1 s away", "gap_2.5s": "Neighbours 2.5 s away",
             "gap_5s": "Neighbours 5 s away", "gap_10s": "Neighbours 10 s away",
             "other_session": "Same object, other session"}


def summary(clf="random_forest"):
    s = read("rq2_rq3_summary.csv")
    return s[s.classifier == clf]


def accuracy_figure():
    s = summary()
    s = s[s.auditor == "none"].set_index("condition")
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    y = np.arange(len(COND_ORDER))[::-1]
    acc = [s.at[c, "acc_mean"] * 100 for c in COND_ORDER]
    cols = [BLUE if c.startswith("gap_") else GREY for c in COND_ORDER]
    ax.barh(y, acc, color=cols, height=0.64)
    for yi, c, a in zip(y, COND_ORDER, acc):
        lab = f"{a:.1f}%" if c == "clean" else f"{a:.1f}%   (+{s.at[c, 'inflation_pp']:.1f})"
        ax.text(a + 1, yi, lab, va="center", fontsize=9.5, color=INK)
    clean = acc[0]
    ax.axvline(clean, color=INK, lw=1.1, ls="--")
    ax.text(clean + 0.8, len(COND_ORDER) - 0.35, f"honest score {clean:.1f}%", fontsize=9, color=INK, va="bottom")
    ax.axvline(10, color=INK2, lw=0.9, ls=":")
    ax.text(10.6, -0.85, "guessing = 10%", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [COND_TEXT[c] for c in COND_ORDER])
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(-1.1, len(COND_ORDER) + 0.25)
    ax.set_xlabel("Accuracy on the SAME test photos (random forest, average of 10 splits)", color=INK2)
    style(ax)
    save(fig, "fig_accuracy.png")


def curve_figure(clf="random_forest"):
    s = summary(clf)
    s = s[s.auditor == "none"].set_index("condition")
    fit = read("rq2_halflife_fit.csv").set_index("classifier").loc[clf]
    gaps = [c for c in COND_ORDER if c.startswith("gap_")]
    t = np.array([s.at[c, "dt_s"] for c in gaps], float)
    inf = np.array([s.at[c, "inflation_pp"] for c in gaps])
    lo = inf - np.array([s.at[c, "inflation_ci_low"] for c in gaps])
    hi = np.array([s.at[c, "inflation_ci_high"] for c in gaps]) - inf
    c, a, h = fit.floor_c_pp, fit.decaying_part_a_pp, fit.half_life_s
    tt = np.linspace(0, 10.5, 300)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.fill_between(tt, 0, c, color=BLUE, alpha=0.07, lw=0)
    ax.plot(tt, c + a * 2 ** (-tt / h), color=BLUE, lw=1.6, alpha=0.8)
    ax.errorbar(t, inf, yerr=[lo, hi], fmt="o", color=BLUE, ms=7, capsize=3, lw=1.2, zorder=3)
    for ti, v in zip(t, inf):
        last = ti == t.max()
        ax.text(ti + (-0.2 if last else 0.18), v + 1.0, f"+{v:.1f}", ha="right" if last else "left",
                fontsize=9.5, color=INK)
    ax.axhline(c, color=BLUE, lw=1, ls="--")
    ax.text(7.5, c - 1.6, f"floor: about +{c:.0f} points that never fades", ha="center", va="top", fontsize=9,
            color=INK)
    os_v = s.at["other_session", "inflation_pp"]
    ax.axhline(os_v, color=INK2, lw=1, ls=":")
    ax.text(10.5, os_v + 0.6, f"same object, OTHER session: +{os_v:.1f}", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.annotate(f"half-life {h:.2f} s:\nthe fading part halves\nevery {h:.1f} seconds",
                xy=(h, c + a / 2), xytext=(2.0, 22.5), fontsize=9, color=INK,
                arrowprops={"arrowstyle": "->", "color": INK2, "lw": 0.9})
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 28)
    ax.set_xlabel("Time gap between the leaked photos and the test photos (seconds)", color=INK2)
    ax.set_ylabel("Fake points added", color=INK2)
    for sname in ("top", "right"):
        ax.spines[sname].set_visible(False)
    ax.tick_params(length=0)
    save(fig, "fig_curve.png")


def detectors_figure():
    tr = read("rq1_transfer.csv")
    dets = ["midterm_phash_tau8", "midterm_lr", "lr_natural"]
    rec = {(d, p): tr[(tr.detector == d) & (tr.test_positives == p)].recall.iloc[0] * 100
           for d in dets for p in ("synthetic", "natural")}
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    y = np.arange(len(dets))[::-1] * 1.0
    for off, p, alpha, lab in ((0.2, "synthetic", 0.45, "edited copies"), (-0.2, "natural", 1.0, "neighbours (0.5 s)")):
        vals = [rec[(d, p)] for d in dets]
        ax.barh(y + off, vals, height=0.36, color=[DET_COLOUR[d] for d in dets], alpha=alpha)
        for yi, v in zip(y + off, vals):
            ax.text(v + 1, yi, f"{v:.0f}% of {lab}", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [DET_NAME[d] for d in dets])
    ax.set_xlim(0, 125)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of true repeat pairs the detector finds (recall). Light bar = copies, dark bar = neighbours",
                  color=INK2)
    style(ax)
    save(fig, "fig_detectors.png")
    return rec


def missed_figure(clf="random_forest"):
    hv = read("rq3_harm_vs_detection.csv")
    hv = hv[hv.classifier == clf].set_index(["condition", "auditor"])
    dets = ["midterm_phash_tau8", "midterm_lr", "lr_natural"]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    y = np.arange(len(dets))[::-1] * 1.0
    for off, cond, alpha, lab in ((0.2, "synthetic_easy", 0.45, "easy copies"), (-0.2, "gap_0.5s", 1.0, "0.5 s neighbours")):
        vals = [hv.at[(cond, d), "harmful_missed_frac"] * 100 for d in dets]
        ax.barh(y + off, vals, height=0.36, color=[DET_COLOUR[d] for d in dets], alpha=alpha)
        for yi, v in zip(y + off, vals):
            ax.text(v + 1, yi, f"misses {v:.1f}% ({lab})", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(y, [DET_NAME[d] for d in dets])
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of HARMFUL leaks the detector never flags (lower is better)", color=INK2)
    style(ax)
    save(fig, "fig_missed.png")


def cleaning_figure(clf="random_forest"):
    s = summary(clf).set_index(["condition", "auditor"])
    auds = ["none", "midterm_phash_tau8", "midterm_lr", "lr_natural"]
    names = ["No cleaning", "Cleaned with pHash", "Cleaned with my\nmidterm detector", "Cleaned with the\nneighbour detector"]
    cols = [GREY, BLUE, ORANGE, AQUA]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.1), sharey=True)
    for ax, cond, title in ((axes[0], "synthetic_easy", "Leak = easy edited copies"),
                            (axes[1], "gap_0.5s", "Leak = neighbours 0.5 s away")):
        vals = [s.at[(cond, a), "inflation_pp"] for a in auds]
        y = np.arange(len(auds))[::-1]
        ax.barh(y, [max(v, 0) for v in vals], color=cols, height=0.62)
        for yi, v in zip(y, vals):
            ax.text(max(v, 0) + 1, yi, f"{v:+.1f} points", va="center", fontsize=9.5, color=INK)
        ax.set_yticks(y, names)
        ax.set_xlim(0, 80)
        ax.set_title(title)
        ax.set_xlabel("Fake points left after cleaning", color=INK2)
        style(ax)
    fig.subplots_adjust(wspace=0.08)
    save(fig, "fig_cleaning.png")


def make_all(cfg):
    os.makedirs(FIG, exist_ok=True)
    info, samples, row = make_tiles()
    features_figure(samples, row, cfg)
    info["phash_bits"] = phash_bits_figure(samples, row)
    info["phash_avg"] = phash_distance_figure()
    info["colour"] = colour_figure()
    accuracy_figure()
    curve_figure()
    info["recall"] = detectors_figure()
    missed_figure()
    cleaning_figure()
    return info
