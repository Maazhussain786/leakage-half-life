"""Build report/results_explained_simple.pdf: the whole image project and its final results in
plain words, with pictures. Every result number is read from the results CSVs.

    .venv/Scripts/python report/explainer/build_explainer.py

Needs Microsoft Edge or Google Chrome (headless print to PDF).
"""
import os
import string
import subprocess
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import make_explainer_figs as figs  # noqa: E402
from src.config import abspath, load_config  # noqa: E402

HTML = os.path.join(HERE, "results_explained.html")
PDF = os.path.join(ROOT, "report", "results_explained_simple.pdf")
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
EDIT_TEXT = {"jpeg_q30": "Lower JPEG quality", "brightness": "Brighter or darker",
             "downup64": "Shrunk, then enlarged", "crop80": "Cropped and zoomed",
             "hflip": "Mirrored", "blur_jpeg50": "Blurred + JPEG"}


def f1(x):
    return f"{x:.1f}"


def numbers(info, cfg):
    R = "results/halflife"
    s = pd.read_csv(abspath(f"{R}/rq2_rq3_summary.csv")).set_index(["classifier", "condition", "auditor"])
    fit = pd.read_csv(abspath(f"{R}/rq2_halflife_fit.csv")).set_index("classifier")
    hv = pd.read_csv(abspath(f"{R}/rq3_harm_vs_detection.csv")).set_index(["classifier", "condition", "auditor"])
    tr = pd.read_csv(abspath(f"{R}/rq1_transfer.csv"))
    knn = pd.read_csv(abspath(f"{R}/rq1_candidate_recall.csv")).set_index("positives")
    edge = pd.read_csv(abspath(f"{R}/rq2_inflation_by_nearest_gap.csv"))
    runs = pd.read_csv(abspath(f"{R}/rq2_rq3_runs.csv"))
    mid = pd.read_csv(abspath("results/diagnostics/fixed_test_summary.csv")).set_index(["classifier", "condition"])

    def acc(c, clf="random_forest"):
        return s.at[(clf, c, "none"), "acc_mean"] * 100

    def inf(c, aud="none", clf="random_forest"):
        return s.at[(clf, c, aud), "inflation_pp"]

    def miss(c, aud):
        return hv.at[("random_forest", c, aud), "harmful_missed_frac"] * 100

    def rec(det, pos):
        return tr[(tr.detector == det) & (tr.test_positives == pos)].recall.iloc[0] * 100

    def ap(det, pos):
        return tr[(tr.detector == det) & (tr.test_positives == pos)].average_precision.iloc[0] * 100

    rf, sv = fit.loc["random_forest"], fit.loc["linear_svm"]
    e = edge[(edge.classifier == "random_forest") & (edge.condition == "gap_0.5s")].set_index("edge")
    hc = cfg["halflife"]
    n_seeds = len(hc["seeds"])
    N = {
        "rf_clean": f1(acc("clean")), "svm_clean": f1(acc("clean", "linear_svm")),
        "rf_easy": f1(acc("synthetic_easy")), "rf_hard": f1(acc("synthetic_hard")),
        "rf_05": f1(acc("gap_0.5s")), "rf_10": f1(acc("gap_10s")), "rf_os": f1(acc("other_session")),
        "inf_easy": f1(inf("synthetic_easy")), "inf_hard": f1(inf("synthetic_hard")),
        "inf05": f1(inf("gap_0.5s")), "inf1": f1(inf("gap_1s")), "inf25": f1(inf("gap_2.5s")),
        "inf10": f1(inf("gap_10s")), "inf_os": f1(inf("other_session")),
        "inf05_lo": f1(s.at[("random_forest", "gap_0.5s", "none"), "inflation_ci_low"]),
        "inf05_hi": f1(s.at[("random_forest", "gap_0.5s", "none"), "inflation_ci_high"]),
        "svm_inf05": f1(inf("gap_0.5s", clf="linear_svm")), "svm_inf_easy": f1(inf("synthetic_easy", clf="linear_svm")),
        "hl_rf": f"{rf.half_life_s:.2f}", "hl_rf_lo": f"{rf.half_life_ci_low:.2f}", "hl_rf_hi": f"{rf.half_life_ci_high:.2f}",
        "floor_rf": f1(rf.floor_c_pp), "floor_rf_r": f"{rf.floor_c_pp:.0f}",
        "hl_svm": f"{sv.half_life_s:.2f}", "hl_svm_lo": f"{sv.half_life_ci_low:.2f}", "hl_svm_hi": f"{sv.half_life_ci_high:.2f}",
        "floor_svm": f1(sv.floor_c_pp),
        "ph_syn": f1(rec("midterm_phash_tau8", "synthetic")), "ph_nat": f1(rec("midterm_phash_tau8", "natural")),
        "phn_nat": f1(rec("phash_natural_tau", "natural")),
        "mlr_syn": f1(rec("midterm_lr", "synthetic")), "mlr_nat": f1(rec("midterm_lr", "natural")),
        "lrn_syn": f1(rec("lr_natural", "synthetic")), "lrn_nat": f1(rec("lr_natural", "natural")),
        "mlr_ap_syn": f1(ap("midterm_lr", "synthetic")), "mlr_ap_nat": f1(ap("midterm_lr", "natural")),
        "knn_syn": f1(knn.at["synthetic", "retrieved_by_knn"] * 100),
        "knn_nat": f1(knn.at["natural", "retrieved_by_knn"] * 100),
        "ph_miss05": f1(miss("gap_0.5s", "midterm_phash_tau8")), "mlr_miss05": f1(miss("gap_0.5s", "midterm_lr")),
        "lrn_miss05": f1(miss("gap_0.5s", "lr_natural")), "lrn_miss_easy": f1(miss("synthetic_easy", "lr_natural")),
        "mlr_miss10": f1(miss("gap_10s", "midterm_lr")), "ph_miss10": f1(miss("gap_10s", "midterm_phash_tau8")),
        "os_miss": f"{miss('other_session', 'lr_natural'):.0f}",
        "harm05": f"{int(hv.at[('random_forest', 'gap_0.5s', 'midterm_lr'), 'harmful_test_frames'])}",
        "cl_ph_easy": f1(inf("synthetic_easy", "midterm_phash_tau8")), "cl_ph_05": f1(inf("gap_0.5s", "midterm_phash_tau8")),
        "cl_mlr_05": f1(inf("gap_0.5s", "midterm_lr")), "cl_lrn_05": f1(inf("gap_0.5s", "lr_natural")),
        "cl_lrn_easy": f1(inf("synthetic_easy", "lr_natural")),
        "edge0": f1(e.at[0, "inflation_pp"]), "edge4": f1(e.at[4, "inflation_pp"]),
        "mid_burst": f"{mid.at[('random_forest', 'burst_leak'), 'acc_mean'] * 100:.0f}",
        "n_seeds": str(n_seeds), "block": str(hc["block_frames"]),
        "per_cat": str(hc["shared_clean_per_category"]),
        "n_train": f"{int(runs.n_train.iloc[0]):,}",
        "n_test": str(10 * 3 * hc["block_frames"]),
        "bits_easy": f"{info['phash_avg']['Easy edited copy']:.0f}",
        "bits_hard": f"{info['phash_avg']['Hard edited copy']:.0f}",
        "bits_05": f"{info['phash_avg']['Neighbour 0.5 s away']:.0f}",
        "bits_10": f"{info['phash_avg']['Neighbour 10 s away']:.0f}",
        "bits_diff": f"{info['phash_avg']['A different object']:.0f}",
        "ex_bits_easy": str(info["phash_bits"]["synthetic_easy"]), "ex_bits_05": str(info["phash_bits"]["gap_0.5s"]),
        "col_05": f"{info['colour']['Neighbour 0.5 s away']:.2f}", "col_10": f"{info['colour']['Neighbour 10 s away']:.2f}",
        "col_os": f"{info['colour']['Same object, other session']:.2f}",
        "col_diff": f"{info['colour']['A different object']:.2f}",
        "easy_kind": EDIT_TEXT[info["easy_kind"]].lower(), "hard_kind": EDIT_TEXT[info["hard_kind"]].lower(),
        "sessions": ", ".join(str(x) for x in info["sessions"]),
        "tau": "8",
    }
    return N


def tiles(items, cls="tiles"):
    cells = "".join(f'<figure class="{c}"><img src="figs/{src}.png"><figcaption>{cap}</figcaption></figure>'
                    for src, cap, c in items)
    return f'<div class="{cls}">{cells}</div>'


def gap_strip(gaps=(0.5, 1, 2.5, 5, 10), n=30, m=5, dt=0.5):
    rows = []
    for g in gaps:
        k = round(g / dt)
        cells = "".join('<i class="t"></i>' if j < m else ('<i class="l"></i>' if m - 1 + k <= j <= m + k + 3
                        else '<i></i>') for j in range(n))
        rows.append(f'<div class="srow"><span>{g:g} s gap</span>{cells}</div>')
    return "".join(rows)


def build_html(info, N):
    cats = info["categories"]
    t = {}
    t["cat_tiles"] = tiles([(f"cat_{i}", c, "sm") for i, c in enumerate(cats)], "tiles ten")
    t["sess_tiles"] = tiles([(f"sess_{i}", f"session {x}", "") for i, x in enumerate(info["sessions"])])
    t["copy_tiles"] = tiles([("tile_test", "<b>Test photo</b>", "hl")] +
                            [(f"edit_{k}", f"easy: {EDIT_TEXT[k]}", "") for k in ("jpeg_q30", "brightness", "downup64")] +
                            [(f"edit_{k}", f"hard: {EDIT_TEXT[k]}", "") for k in ("crop80", "hflip", "blur_jpeg50")],
                            "tiles seven")
    t["nb_tiles"] = tiles([("tile_test", "<b>Test photo</b>", "hl")] +
                          [(f"tile_gap_{g}s", f"{g} s away", "") for g in ("0.5", "1", "2.5", "5", "10")], "tiles six")
    t["other_tiles"] = tiles([("tile_test", "<b>Test photo</b>", "hl"),
                              ("tile_other_session", "Same can, other session", ""),
                              ("tile_clean", f"Another {info['clean_label']} (honest training photo)", "")], "tiles six")
    t["gap_strip"] = gap_strip()
    body = string.Template(open(os.path.join(HERE, "explainer_template.html"), encoding="utf-8").read())
    return body.substitute({**N, **t})


def print_pdf():
    exe = next((b for b in BROWSERS if os.path.exists(b)), None)
    if exe is None:
        raise SystemExit("Edge or Chrome is needed to print the PDF")
    with tempfile.TemporaryDirectory() as prof:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--print-to-pdf-no-header", f"--user-data-dir={prof}", f"--print-to-pdf={PDF}",
                        "file:///" + HTML.replace("\\", "/")], check=True, timeout=180)


if __name__ == "__main__":
    cfg = load_config()
    info = figs.make_all(cfg)
    N = numbers(info, cfg)
    with open(HTML, "w", encoding="utf-8") as f:
        f.write(build_html(info, N))
    print_pdf()
    print("wrote", os.path.relpath(PDF, ROOT))
