"""Explainer: the train/test split and the smart checker, shown on the real pictures of run 42.
Usage as make_simple_video.py (tts / stills / render)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [HERE, ROOT]
import make_simple_video as m
from make_simple_video import BLUE, CARD, GREEN, GREY, INK, LINE, ORANGE, RED, SOFT, TEAL, people, scene

m.SCENES.clear()
m.WORK = f"{m.TOOLS}/split"
m.NARR, m.BUILD, m.OUT = f"{m.WORK}/narration", f"{m.WORK}/build", f"{m.TOOLS}/split_and_checker_explained.mp4"
m.SAY.update({"6,000": "six thousand", "480": "four hundred and eighty"})
PURPLE, GOLD = "#7a4fc4", "#c99700"
TYPES = [(range(46, 51), "remotes", 46), (range(41, 46), "cups", 42), (range(6, 11), "phones", 9)]
NORMAL = ["C_01_48_010", "C_07_47_260", "C_04_49_070", "C_10_47_212", "C_01_47_050"]     # clean block, run 42
EXAM = [(1, k) for k in range(4, -1, -1)] + [(7, k) for k in range(25, 30)] + [(10, k) for k in range(25, 30)]
OK_CLEAN = [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1]
OK_EASY = [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]


def path(sid):
    s, o = sid.split("_")[1:3]
    if sid.endswith("_v1"):
        return f"{ROOT}/data/derived/variants/easy/o{o}/{sid}.png"
    if sid.endswith("_v2"):
        return f"{ROOT}/data/derived/variants/hard/o{o}/{sid}.png"
    return f"{ROOT}/data/raw/core50_128x128/s{int(s)}/o{int(o)}/{sid}.png"


def resources():
    import cv2
    import numpy as np
    import make_video as mv
    from src import features
    from src.config import load_config
    read = lambda sid: cv2.cvtColor(cv2.imread(path(sid)), cv2.COLOR_BGR2RGB)
    R = {f"o{o}": mv.frames(1, o)[3] for r, _, _ in TYPES for o in r}
    for s in (1, 4, 7, 10):
        R.update({f"v{s}_{k}": im for k, im in enumerate(mv.frames(s, 46))})
        for o in range(47, 51):
            R[f"t{o}_{s}"] = mv.frames(s, o)[3]
    R.update({f"n{j}": read(x) for j, x in enumerate(NORMAL)})
    R.update({f"e{k}": read(f"C_07_46_{k}0_v1") for k in range(25, 30)})
    R["t47n"] = mv.frames(1, 47)[4]
    fc = load_config()["features"]
    H = [features.image_features(path(x), fc)[0].reshape(8, 8)
         for x in ("C_07_46_250", "C_07_46_250_v1", "C_07_46_240", NORMAL[0])]
    for j, b in enumerate(H):
        im = np.full((160, 160, 3), 215, np.uint8)
        for r in range(8):
            for k in range(8):
                col = (214, 58, 59) if b[r, k] != H[0][r, k] else ((35, 38, 48) if b[r, k] else (255, 255, 255))
                im[r * 20 + 1:r * 20 + 19, k * 20 + 1:k * 20 + 19] = col
        R[f"fp{j}"] = im
    return R


m.resources = resources


def check_numbers():
    """Stop if any number in the script differs from the results files."""
    import joblib
    import numpy as np
    import pandas as pd
    from src import detectors, features, pairs
    from src.config import load_config
    d = f"{ROOT}/results/halflife/"
    s = pd.read_csv(d + "rq2_rq3_summary.csv").set_index(["classifier", "condition", "auditor"])
    a = lambda c, u="none", k="random_forest": round(100 * s.loc[(k, c, u), "acc_mean"], 1)
    i = lambda c, u: round(s.loc[("random_forest", c, u), "inflation_pp"], 1) + 0.0
    assert [a("clean"), a("synthetic_easy"), a("gap_0.5s"), a("gap_10s"), a("other_session")] == [37.9, 97.7, 56.9, 48.8, 40.0]
    assert a("gap_0.5s", "lr_natural") == 45.7
    assert [a("clean", k="linear_svm"), a("synthetic_easy", k="linear_svm")] == [31.1, 88.1]
    au = ["none", "midterm_phash_tau8", "midterm_lr", "lr_natural"]
    assert [i("gap_0.5s", u) for u in au] == [19.1, 19.6, 14.3, 7.9]
    assert [i("synthetic_easy", u) for u in au] == [59.9, 0.3, -0.1, 19.4]
    t = pd.read_csv(d + "rq1_transfer.csv").set_index(["detector", "test_positives"])["recall"]
    assert [round(100 * t[(u, k)], 1) for u in au[1:] for k in ("synthetic", "natural")] == [68.3, 3.3, 86.6, 37.6, 73.4, 68.4]
    sp = pd.read_csv(f"{ROOT}/results/diagnostics/split_summary.csv").set_index(["classifier", "split_type"])["acc_mean"]
    assert [round(100 * sp[("random_forest", k)], 1) for k in ("random", "reference_group")] == [82.6, 41.5]
    p = pd.read_csv(d + "rq2_rq3_predictions.csv.gz")
    p = p[(p.seed == 42) & (p.classifier == "random_forest") & (p.auditor == "none")].set_index(["condition", "test_sample"])["correct"]
    ids = [f"C_{v:02d}_46_{k * 10:03d}" for v, k in EXAM]
    assert [p[("clean", x)] for x in ids] == OK_CLEAN and [p[("synthetic_easy", x)] for x in ids] == OK_EASY
    f = [features.image_features(path(x), load_config()["features"])
         for x in ("C_07_46_250", "C_07_46_250_v1", "C_07_46_240", NORMAL[0])]
    F = {k: np.stack([r[j] for r in f]) for j, k in enumerate(("phash", "dhash", "hog", "hist", "gray"))}
    X = pairs.pair_features(F, np.array([(0, 1), (0, 2), (0, 3)]), n_jobs=1)
    got = [[round(x[0] * 64), round(x[1] * 64)] + [round(v, 2) for v in x[2:]] for x in X]
    assert [list(map(float, g)) for g in zip(*got)] == [list(map(float, c[1])) for c in CLUES], got
    for file, vals in ((f"{ROOT}/results/models/detector_lr.joblib", SC_COPY), (d + "models/lr_natural.joblib", SC_NEI)):
        assert [round(float(v), 2) for v in detectors.scores(joblib.load(file), X)[1]] == vals
    print("all numbers match the results files")


# ------------------------------------------------------------------------------------------ scenes
@scene("c01", "",
       "Hi! In this video, we will look at two things, slowly. First, how we split the pictures. Second, how the smart "
       "checker works.",
       "We will use real pictures from our dataset. And one grey remote control will be our main example.")
def c01(c):
    A = c.page(0)
    c.text(8, 7.4, "The split and the smart checker", 54, INK, A, bold=True)
    c.text(8, 6.5, "with real pictures from the project", 30, SOFT, A)
    c.img("o41", 2.0, 2.4, 3.2, A * c.on(0, 1))
    c.img("o46", 6.2, 2.2, 3.6, A * c.on(0, 1, 0.4), ec=BLUE if c.on(1, 1) > 0.5 else None)
    c.img("o6", 10.8, 2.4, 3.2, A * c.on(0, 1, 0.8))


@scene("c02", "1.  The pictures",
       "Our dataset is called CORe50. Here are its remote controls. There are 5 different ones.",
       "Look at the first remote. It was filmed 4 times, in 4 different places. A wall, the grass, a wooden floor, and "
       "a garden.",
       "Each video gives us 30 pictures, one every half second. The hand keeps turning the remote.",
       "We have 10 types of objects, not only remotes. So 10 types, times 5 objects, times 4 videos, times 30 pictures, "
       "makes 6,000 pictures.")
def c02(c):
    A = c.page(0, 1)
    for j in range(5):
        c.img(f"o{46 + j}", 0.9 + j * 2.9, 3.4, 2.6, A * c.on(0, 1, j * 0.25))
        c.text(2.2 + j * 2.9, 2.95, f"remote {j + 1}", 26, SOFT, A * c.on(0, 1, j * 0.25))
    B = c.page(1, 2)
    for j, (s, n) in enumerate(((1, "wall"), (4, "grass"), (7, "wooden floor"), (10, "garden"))):
        c.img(f"v{s}_3", 0.9 + j * 3.65, 3.2, 3.2, B * c.on(1, 1, j * 0.3))
        c.text(2.5 + j * 3.65, 2.7, n, 28, SOFT, B * c.on(1, 2, j * 0.7), bold=True)
    c.text(8, 7.3, "one remote, 4 videos", 36, INK, B, bold=True)
    C = c.page(2, 3)
    for k in range(30):
        c.img(f"v7_{k}", 0.65 + (k % 10) * 1.48, 5.4 - (k // 10) * 1.55, 1.4, C * c.on(2, 0, k * 0.08))
    c.text(8, 7.4, "1 video  =  30 pictures", 36, INK, C, bold=True)
    D = c.page(3)
    for j, (n, s) in enumerate((("10", "types"), ("5", "objects"), ("4", "videos"), ("30", "pictures"))):
        a = D * c.on(3, 1, j * 1.1)
        c.rect(0.9 + j * 3.65, 4.3, 3.0, 2.3, CARD, a, ec=BLUE, lw=4, r=0.25)
        c.text(2.4 + j * 3.65, 5.8, n, 52, BLUE, a, bold=True)
        c.text(2.4 + j * 3.65, 4.85, s, 28, SOFT, a)
        if j:
            c.text(0.58 + j * 3.65, 5.45, "×", 40, SOFT, a, bold=True)
    c.text(8, 2.9, "=  6,000 pictures", 50, INK, D * c.on(3, 1, 4.8), bold=True)


@scene("c03", "2.  The split, step one: hide one object",
       "Now the split. We must decide which pictures are for practice, and which are for the exam.",
       "From the 5 remotes, we hide one. In this run, it is the grey one. The other 4 are for practice.",
       "We do the same with the cups, and the phones, and every other type.",
       "So 40 objects are for practice, and 10 objects are for the exam. The computer never practises with the 10 "
       "hidden objects.",
       "Then we repeat everything 10 times, and choose the hidden objects at random each time.")
def c03(c):
    c.text(9.6, 7.75, "PRACTICE", 30, SOFT, c.on(1, 2), bold=True)
    c.text(3.6, 7.75, "EXAM (hidden)", 30, BLUE, c.on(1, 1), bold=True)
    for r, (objs, name, held) in enumerate(TYPES):
        on = c.on(0) if r == 0 else c.on(2, 0, (r - 1) * 1.0)
        y = 5.5 - r * 1.95
        c.text(1.2, y + 0.85, name, 26, INK, on, bold=True)
        c.img(f"o{held}", 2.75, y, 1.75, on, ec=BLUE if c.on(1, 1) > 0.5 else None)
        for j, o in enumerate(x for x in objs if x != held):
            c.img(f"o{o}", 6.0 + j * 1.9, y, 1.75, on, ec=GREY if c.on(1, 2) > 0.5 else None, lw=3)
    c.text(14.6, 6.4, "40 objects\npractice", 27, SOFT, c.on(3), bold=True)
    c.text(14.6, 4.6, "10 objects\nexam", 27, BLUE, c.on(3, 0, 1.6), bold=True)
    c.text(14.6, 2.6, "repeat\n10 times", 27, GREEN, c.on(4), bold=True)


@scene("c04", "3.  Why not just mix the pictures?",
       "Many projects do something easier. They mix all pictures, and take 20 percent for the exam. Let us see why that "
       "is dangerous here.",
       "These pictures come from one video of the remote. In a random mix, some go to the exam, and their neighbours go "
       "to practice.",
       "So the computer sees almost the same picture before the exam. That is leakage.",
       "In an earlier test, we tried both ways, with the same model. The random mix gave 82.6 percent. Splitting by object gave only 41.5 "
       "percent.",
       "The higher number is not better. It is too easy, because the computer already knows those objects.")
def c04(c):
    A = c.page(0, 3)
    exam = (2, 6)
    p = c.on(1, 1, 0, 1.0)
    for i in range(9):
        y = m.lerp(4.1, 1.95 if i in exam else 5.4, p)
        hot = c.on(2) > 0.5 and i in (1, 2, 3)
        c.img(f"v7_{i + 14}", 1.9 + i * 1.52, y, 1.44, A * (1 - 0.7 * c.on(2) * (i not in (1, 2, 3))), ec=ORANGE if hot else None)
    c.text(1.0, 6.1, "practice", 26, SOFT, A * p, bold=True)
    c.text(1.0, 2.65, "exam", 26, BLUE, A * p, bold=True)
    c.text(10.0, 4.35, "almost the same picture on both sides", 30, ORANGE, A * c.on(2), bold=True)
    B = c.page(3)
    c.score(5.0, 82.6, "random mix", B * c.on(3, 1), ORANGE, p=c.on(3, 1, 0.3, 1.2), size=36)
    c.score(11.0, 41.5, "split by object", B * c.on(3, 2), BLUE, p=c.on(3, 2, 0.3, 1.2), size=36)
    c.text(5.0, 1.55, "too easy", 28, ORANGE, B * c.on(4, 1), bold=True)
    c.text(11.0, 1.55, "honest", 28, GREEN, B * c.on(4, 1), bold=True)


@scene("c05", "4.  The split, step two: the exam pictures",
       "Now look at the hidden remote. It has 4 videos.",
       "We keep one video aside. In this run, it is the grass video. We will use it later, for a special test.",
       "From each of the other 3 videos, we take 5 pictures in a row, from one end of the video. These are the exam "
       "pictures.",
       "3 videos, times 5 pictures, makes 15 exam pictures for the remote. With 10 types, that is 150 exam pictures in "
       "each run.")
def c05(c):
    for r, (s, n) in enumerate(((1, "wall"), (7, "floor"), (10, "garden"), (4, "grass"))):
        y = 6.25 - r * 1.5
        side = s == 4
        a = c.on(0, 1, r * 0.2)
        c.text(1.25, y + 0.65, n, 26, SOFT, a, bold=True)
        ks = range(25, 30) if s in (7, 10) else range(0, 5)
        show = [k for k in (list(range(0, 25, 5)) + list(ks) if s in (7, 10) else list(ks) + list(range(9, 30, 5)))]
        for i, k in enumerate(show):
            ex = k in ks and not side
            c.img(f"v{s}_{k}", 2.4 + i * 1.06 + (0.25 if i > 4 else 0), y + 0.1, 1.0,
                  a * (1 - (0.6 * c.on(1) if side else 0 if ex else 0.72 * c.on(2))),
                  ec=BLUE if ex and c.on(2) > 0.5 else None)
    c.text(14.45, 2.4, "kept aside", 27, ORANGE, c.on(1), bold=True)
    c.text(7.8, 7.85, "blue  =  exam pictures", 28, BLUE, c.on(2, 1), bold=True)
    c.text(14.45, 6.9, "3 × 5  =  15", 27, BLUE, c.on(3), bold=True)
    c.text(14.45, 4.9, "10 types:\n150 exam\npictures", 27, BLUE, c.on(3, 1), bold=True)


@scene("c06", "5.  The split, step three: the practice pictures",
       "Now the practice pictures. They come from the other 4 remotes.",
       "Those 4 remotes have 480 pictures. We pick 300 of them at random. We do this for all 10 types, so that is 3,000 "
       "pictures.",
       "Then we add 150 more pictures. So the computer always practises with 3,150.",
       "The 3,000 stay the same in every test. Only the last 150 change. That is the trick of our whole experiment.")
def c06(c):
    for i, o in enumerate(range(47, 51)):
        for j, s in enumerate((1, 4, 7, 10)):
            c.img(f"t{o}_{s}", 0.8 + (i * 4 + j) % 8 * 1.82, 6.0 - (i * 4 + j) // 8 * 1.8, 1.7, c.on(0, 1, (i * 4 + j) * 0.07))
    c.rect(0.8, 2.2, 11.6, 1.3, GREY, c.on(1, 2), r=0.12)
    c.text(6.6, 2.85, "3,000 always the same  (300 per type)", 30, "white", c.on(1, 2), bold=True)
    c.rect(12.6, 2.2, 1.9, 1.3, ORANGE, c.on(2), r=0.12)
    c.text(13.55, 2.85, "150", 34, "white", c.on(2), bold=True)
    c.text(13.55, 1.8, "only this changes", 24, ORANGE, c.on(3, 1), bold=True)


@scene("c07", "6.  What do we put in the 150?",
       "So what goes into those 150 places? Here are 5 exam pictures of our remote, from the floor video.",
       "First test: normal pictures. They show other remotes, so nothing is leaked. This gives the honest score.",
       "Second test: easy copies. These are the exam pictures with a small change, like a different brightness, or lower "
       "quality.",
       "Third test: neighbours. These come from the same video, and start half a second away from the exam pictures.",
       "We also tried neighbours that are 1 second, and up to 10 seconds away.",
       "Last test: the grass video that we kept aside. It is the same remote, but in another place.")
def c07(c):
    rows = [("exam pictures", BLUE, [f"v7_{k}" for k in range(25, 30)], (0, 1)),
            ("normal", GREY, [f"n{j}" for j in range(5)], (1, 0)),
            ("easy copies", TEAL, [f"e{k}" for k in range(25, 30)], (2, 0)),
            ("neighbours", ORANGE, [f"v7_{k}" for k in range(24, 19, -1)], (3, 0)),
            ("other video", PURPLE, [f"v4_{k}" for k in range(5)], (5, 0))]
    note = ["", "other remotes", "same picture,\nsmall change", "same video,\n½ second away", "same remote,\nother place"]
    for r, (n, col, keys, (b, s)) in enumerate(rows):
        y, a = 6.75 - r * 1.32 - (0.12 if r else 0), c.on(b, s)
        c.text(0.6, y + 0.6, n, 27, col, a, ha="left", bold=True)
        for j, k in enumerate(keys):
            c.img(k, 4.3 + j * 1.36, y, 1.2, a, ec=col, lw=3)
        c.text(11.5, y + 0.6, note[r], 24, SOFT, a, ha="left")
    c.text(15.3, 6.75 - 3 * 1.32 + 0.48, "… to\n10 s", 24, ORANGE, c.on(4), bold=True)


@scene("c08", "7.  Where the neighbours are in the video",
       "Here is the whole floor video. All 30 pictures, in order.",
       "The blue ones, at the end, are the exam.",
       "The orange ones are the half second neighbours. They come just before the exam pictures.",
       "The yellow ones are the 10 second neighbours. They are far away, near the start.",
       "We always use a block of pictures. This way, no practice picture is closer to the exam than we planned.")
def c08(c):
    for k in range(30):
        ex, ne, fa = k >= 25, 20 <= k < 25, 1 <= k <= 5
        ec = BLUE if ex and c.on(1) > 0.5 else ORANGE if ne and c.on(2) > 0.5 else GOLD if fa and c.on(3) > 0.5 else None
        c.img(f"v7_{k}", 0.65 + (k % 10) * 1.48, 5.5 - (k // 10) * 1.55, 1.36,
              c.on(0, 1, k * 0.04) * (1 - 0.6 * c.on(1) * (ec is None)), ec=ec, lw=6)
    for x, s, col, b in ((13.0, "exam", BLUE, 1), (8.0, "½ second away", ORANGE, 2), (3.0, "10 seconds away", GOLD, 3)):
        c.text(x, 7.6, s, 30, col, c.on(b), bold=True)


def marks(c, y, ok, a, beat, sent):
    for i, (s, k) in enumerate(EXAM):
        c.img(f"v{s}_{k}", 0.65 + i * 0.985, y, 0.9, a, ec=(GREEN if ok[i] else RED) if c.on(beat, sent, i * 0.06) > 0.5 else None, lw=5)


@scene("c09", "8.  What happened?",
       "Here are the 15 exam pictures of our remote, from one real run. Green means the computer was right. Red means it "
       "was wrong.",
       "With normal pictures, it got 7 out of 15 right.",
       "With easy copies in the practice data, it got 14 out of 15.",
       "Now the average for all objects, and all 10 runs. The honest score was 37.9 percent. This is our final test, "
       "so it is not the same as the 41.5 from the earlier one. With easy copies, it jumped to 97.7.",
       "With neighbours half a second away, it was 56.9. At 10 seconds, it was 48.8.",
       "With the other video of the same object, it was only 40.0. That is very close to the honest score.",
       "So pictures from the same video help the computer cheat, even when they are not copies.")
def c09(c):
    A = c.page(0, 3)
    c.text(0.65, 7.2, "normal practice pictures", 30, INK, A, ha="left", bold=True)
    marks(c, 5.7, OK_CLEAN, A, 1, 0)
    c.text(15.3, 7.2, "7 of 15 right", 32, BLUE, A * c.on(1), ha="right", bold=True)
    b = A * c.on(2)
    c.text(0.65, 4.4, "easy copies added", 30, TEAL, b, ha="left", bold=True)
    marks(c, 2.9, OK_EASY, b, 2, 0)
    c.text(15.3, 4.4, "14 of 15 right", 32, TEAL, b, ha="right", bold=True)
    B = c.page(3)
    for x, v, n, col, bt, s in ((2.2, 37.9, "honest", BLUE, 3, 1), (5.1, 97.7, "easy copies", TEAL, 3, 3),
                                (8.0, 56.9, "½ second", ORANGE, 4, 0), (10.9, 48.8, "10 seconds", GOLD, 4, 1),
                                (13.8, 40.0, "other video", PURPLE, 5, 0)):
        c.score(x, v, n, B * c.on(bt, s), col, p=c.on(bt, s, 0.2, 1.0))
    c.line([1.0, 15.0], [2.5 + 4.6 * 0.379] * 2, BLUE, B * c.on(4), 2.5, "--", 6)


@scene("c10", "9.  The simple checker",
       "Now, how do we catch the cheating? We use a checker. It looks at two pictures and asks: are these almost the "
       "same?",
       "The simple checker uses a fingerprint of 64 small squares. If 8 or fewer squares are different, it says: same.",
       "Our remote and its easy copy have 0 different squares. So the copy is caught.",
       "But the neighbour, half a second away, has 30 different squares. That is far more than 8, so it is missed.",
       "And a totally different remote has 32. So for the simple checker, the neighbour looks like a different object.")
def c10(c):
    A = c.page(0, 1)
    c.img("v7_25", 1.8, 3.0, 4.0, A, ec=BLUE)
    c.img("v7_24", 10.2, 3.0, 4.0, A, ec=ORANGE)
    c.text(8, 5.0, "almost the\nsame?", 38, INK, A * c.on(0, 2), bold=True)
    B = c.page(1)
    c.text(8, 7.85, "8 or fewer different  =  “same”", 30, INK, B * c.on(1, 1), bold=True)
    for j, (n, k, col, v, res, rc, b) in enumerate((
            ("exam picture", "v7_25", BLUE, "", "", INK, 1), ("easy copy", "e25", TEAL, "0 different", "caught", GREEN, 2),
            ("neighbour", "v7_24", ORANGE, "30 different", "missed", RED, 3),
            ("different remote", "n0", SOFT, "32 different", "not the same", SOFT, 4))):
        x, a = 1.05 + j * 3.75, B * c.on(b)
        c.text(x + 1.3, 7.2, n, 26, col, a, bold=True)
        c.img(k, x + 0.25, 4.75, 2.1, a, ec=col, lw=3)
        c.img(f"fp{j}", x + 0.25, 2.45, 2.1, a, ec=LINE, lw=2)
        c.text(x + 1.3, 2.05, v, 26, INK, a * c.on(b, 0, 1.0), bold=True)
        c.text(x + 1.3, 1.55, res, 26, rc, a * c.on(b, 1), bold=True)


CLUES = [("1. fingerprint", [0, 30, 32]), ("2. second fingerprint", [0, 32, 25]), ("3. shape match", [0.95, 0.68, 0.45]),
         ("4. shared colours", [0.85, 0.79, 0.35]), ("5. colour difference", [0.24, 0.25, 2.13]),
         ("6. spot-by-spot match", [0.98, 0.09, 0.22])]


@scene("c11", "10.  The smart checker looks at 6 clues",
       "The smart checker does not trust only one clue. It looks at 6 clues.",
       "Clue one is the same fingerprint. Low means similar. The copy has 0, the neighbour 30, and the different remote "
       "32.",
       "Clue two is another kind of fingerprint. It checks where the picture gets brighter or darker.",
       "Clue three compares the shapes and edges. Here, 1 means a perfect match.",
       "Clue four asks, how many colours do they share? Look at this. The copy has 0.85, and the neighbour has 0.79. But "
       "the different remote has only 0.35.",
       "Clue five measures the colour difference. The neighbour has 0.25, but the different remote has 2.13.",
       "Clue six compares the pictures spot by spot. The neighbour gets only 0.09, because the remote has turned.",
       "So the best clue for a neighbour is colour. The floor, the hand and the remote have the same colours, even when "
       "the remote moves.")
def c11(c):
    xs = (7.2, 10.2, 13.2)
    for x, k, n, col in zip(xs, ("e25", "v7_24", "n0"), ("easy copy", "neighbour", "different remote"), (TEAL, ORANGE, SOFT)):
        c.img(k, x - 0.75, 6.35, 1.5, c.on(0, 1), ec=col, lw=4)
        c.text(x, 6.02, n, 23, col, c.on(0, 1), bold=True)
    c.img("v7_25", 1.9, 6.35, 1.5, c.on(0), ec=BLUE, lw=4)
    c.text(2.65, 6.02, "exam picture", 23, BLUE, c.on(0), bold=True)
    c.text(5.0, 7.1, "compared\nwith", 23, SOFT, c.on(0, 1))
    hint = ["low = similar", "low = similar", "1 = same", "1 = same", "0 = same", "1 = same"]
    for i, (n, vals) in enumerate(CLUES):
        y, a = 5.35 - i * 0.72, c.on(i + 1)
        hot = i in (3, 4)
        c.rect(0.6, y - 0.32, 14.4, 0.64, "#fdeee6" if hot and c.on(7) > 0.5 else CARD, a, ec=LINE, lw=1.5, r=0.08)
        c.text(0.85, y, n, 24, INK, a, ha="left", bold=True)
        c.text(4.35, y, hint[i], 18, SOFT, a, ha="left")
        for x, v in zip(xs, vals):
            c.text(x, y, f"{v:.2f}" if i > 1 else f"{v}", 26, INK, a, bold=True)


@scene("c12", "11.  How the smart checker learns",
       "But how does it use the 6 clues? It learns from examples. This method is called logistic regression.",
       "We show it many pairs of pictures, and we tell it the right answer: same, or not the same.",
       "From these, it learns which clues are important. Then for a new pair, it gives one score between 0 and 1.",
       "If the score is above a cut-off line, it says: same.",
       "The checker also needs an honest split. For the remotes, 3 were for learning, 1 was for choosing the cut-off, and "
       "1 was only for testing.")
def c12(c):
    A = c.page(0, 2)
    c.text(8, 7.55, "Logistic regression: learn from examples", 36, INK, A * c.on(0, 2), bold=True)
    for r, (p, q, s, col) in enumerate((("t47_1", "t47n", "same", GREEN), ("t48_1", "t49_4", "not the same", RED))):
        y, a = 4.7 - r * 2.7, A * c.on(0, 1, r * 0.8)
        c.img(p, 3.0, y, 2.3, a)
        c.img(q, 5.6, y, 2.3, a)
        c.arrow(8.3, y + 1.15, 9.6, y + 1.15, SOFT, a)
        c.text(11.9, y + 1.15, s, 42, col, A * c.on(1, 0, 1.6 + r * 0.8), bold=True)
    B = c.page(2, 4)
    for i in range(6):
        c.rect(1.0, 6.7 - i * 0.85, 2.6, 0.66, CARD, B, ec=BLUE, lw=3, r=0.1)
        c.text(2.3, 7.03 - i * 0.85, f"clue {i + 1}", 25, BLUE, B, bold=True)
        c.line([3.7, 6.0], [7.03 - i * 0.85, 4.9], GREY, B * c.on(2, 0, 0.8), (3, 2, 2, 7, 7, 3)[i])
    c.rect(6.0, 4.0, 3.2, 1.8, CARD, B * c.on(2, 0, 0.8), ec=INK, lw=4, r=0.25)
    c.text(7.6, 4.9, "smart\nchecker", 32, INK, B * c.on(2, 0, 0.8), bold=True)
    s = B * c.on(2, 1)
    c.arrow(9.4, 4.9, 10.6, 4.9, SOFT, s)
    c.rect(11.6, 2.4, 0.8, 5.0, "#eeede8", s, r=0.1)
    c.text(12.0, 7.7, "1", 28, SOFT, s, bold=True)
    c.text(12.0, 2.05, "0", 28, SOFT, s, bold=True)
    q = B * c.on(3)
    c.line([11.3, 12.7], [5.95, 5.95], RED, q, 5, z=6)
    c.text(12.95, 6.65, "same", 30, GREEN, q, ha="left", bold=True)
    c.text(12.95, 5.95, "cut-off", 24, RED, q, ha="left", bold=True)
    c.text(12.95, 4.2, "not the\nsame", 30, SOFT, q, ha="left", bold=True)
    D = c.page(4)
    c.text(8, 7.4, "The checker's own split", 36, INK, D, bold=True)
    for j, (k, x) in enumerate((("o47", 0.9), ("o48", 3.5), ("o49", 6.1), ("o46", 9.2), ("o50", 12.3))):
        col = SOFT if j < 3 else (ORANGE, BLUE)[j - 3]
        c.img(k, x, 3.4, 2.4, D * c.on(4, 1, (0, 0.2, 0.4, 2.2, 4.4)[j]), ec=col)
    for x, s, col, o in ((4.7, "learning", SOFT, 0.4), (10.4, "choosing the cut-off", ORANGE, 2.2), (13.5, "testing", BLUE, 4.4)):
        c.text(x, 2.8, s, 28 if x != 10.4 else 25, col, D * c.on(4, 1, o), bold=True)


SC_COPY, SC_NEI = [0.99, 0.22, 0.02], [0.95, 0.93, 0.0]


@scene("c13", "12.  Two smart checkers",
       "We made this smart checker in two ways. The first learned only from copies. The second learned from neighbours.",
       "Let us test them on our remote. The first one gives the easy copy 0.99. That is above its line, so it is caught.",
       "But it gives the neighbour only 0.22. That is below the line, so it is missed.",
       "The second one gives the easy copy 0.95, and the neighbour 0.93. Both are above its line, so both are caught.",
       "And both give the different remote almost 0. That is correct.",
       "Remember, this is only one example. Next, we look at all the test pairs.")
def c13(c):
    for x, t, l in ((8.0, "learned from\ncopies", "line: 0.71"), (12.6, "learned from\nneighbours", "line: 0.84")):
        c.text(x, 7.35, t, 30, INK, c.on(0, 1 if x < 9 else 2), bold=True)
        c.text(x, 6.5, l, 24, RED, c.on(0, 1 if x < 9 else 2), bold=True)
    for r, (k, n, col) in enumerate((("e25", "easy copy", TEAL), ("v7_24", "neighbour", ORANGE), ("n0", "different remote", SOFT))):
        y = 4.75 - r * 1.62
        c.img(k, 0.9, y, 1.45, c.on(0), ec=col, lw=4)
        c.text(2.6, y + 0.72, n, 26, col, c.on(0), ha="left", bold=True)
        for x, sc, cut, bt in ((8.0, SC_COPY, 0.71, ((1, 1), (2, 0), (4, 0))[r]), (12.6, SC_NEI, 0.84, ((3, 0), (3, 0), (4, 0))[r])):
            a, hit = c.on(*bt), sc[r] >= cut
            rc = GREEN if hit else (RED if r == 1 else SOFT)
            c.rect(x - 1.75, y + 0.07, 3.5, 1.3, CARD, a, ec=rc, lw=4, r=0.15)
            c.text(x - 0.75, y + 0.72, f"{sc[r]:.2f}", 36, INK, a, bold=True)
            c.text(x + 0.85, y + 0.72, "caught" if hit else ("missed" if r == 1 else "not same"), 24, rc, a, bold=True)


@scene("c14", "13.  How many did they find?",
       "Here is the test on objects that the checkers had never seen. Out of 100 copies, and out of 100 neighbours, how "
       "many were found?",
       "The simple checker found about 68 copies, but only 3 neighbours.",
       "The smart checker that learned from copies found about 87 copies, and 38 neighbours.",
       "The smart checker that learned from neighbours found about 68 neighbours. That is much better. But it found fewer "
       "copies, about 73.",
       "So when it gets better at neighbours, it gets worse at copies.")
def c14(c):
    c.text(0.5, 5.6, "copies\nfound", 26, TEAL, 1, ha="left", bold=True)
    c.text(0.5, 2.9, "neighbours\nfound", 26, ORANGE, 1, ha="left", bold=True)
    for j, (n, a0, b0) in enumerate((("simple checker", 68.3, 3.3), ("smart: from copies", 86.6, 37.6),
                                     ("smart: from neighbours", 73.4, 68.4))):
        x, a, p = 4.6 + j * 4.1, c.on(j + 1), c.on(j + 1, 0, 0.3, 1.0)
        c.text(x, 7.6, n, 26, INK, c.on(0, 0, 0.4 + j * 0.3), bold=True)
        for y, v, col in ((4.7, a0, TEAL), (2.0, b0, ORANGE)):
            c.rect(x - 1.6, y, 3.2, 2.1, CARD, a, ec=col, lw=3, r=0.15)
            c.text(x, y + 1.35, f"{v * p:.1f}%", 42, INK, a, bold=True)
            c.rect(x - 1.3, y + 0.35, 2.6, 0.3, "#eeede8", a, r=0.05, z=3)
            c.rect(x - 1.3, y + 0.35, 2.6 * v / 100 * p, 0.3, col, a, r=0.05, z=4)


@scene("c15", "14.  Cleaning, and what plus 7.9 means",
       "Then we clean. When a checker finds a leaked picture, we take it out, and put a normal picture in its place. So "
       "the practice set still has 3,150 pictures.",
       "Now look at the neighbours, half a second away. The honest score is 37.9. The leaked score is 56.9. That is 19.1 "
       "extra points.",
       "After cleaning with the simple checker, it is still 19.6 extra. So it did not help.",
       "The smart checker that learned from copies brings it to 14.3. The one that learned from neighbours brings it to "
       "7.9.",
       "So plus 7.9 means this. After cleaning, the score is 45.7, and that is still 7.9 points above the honest score.",
       "And what about easy copies? They started with 59.9 extra points. The first two checkers remove almost everything. "
       "But the neighbour checker leaves 19.4.",
       "So, no checker that we tested could remove both kinds of cheating.")
def c15(c):
    A = c.page(0, 1)
    for i, k in enumerate(range(24, 19, -1)):
        c.img(f"v7_{k}", 1.6 + i * 2.6, 5.0, 2.2, A * (1 - 0.65 * c.on(0, 1) * (i < 3)), ec=ORANGE)
        if i < 3:
            c.text(2.7 + i * 2.6, 6.1, "×", 90, RED, A * c.on(0, 1, i * 0.3), bold=True, z=8)
            c.img(f"n{i}", 1.6 + i * 2.6, 2.1, 2.2, A * c.on(0, 1, 2.0 + i * 0.3), ec=GREY)
    c.text(11.6, 3.2, "normal pictures go in\n(example)", 28, SOFT, A * c.on(0, 1, 2.0), bold=True)
    B = c.page(1, 5)
    S, y0 = 0.19, 2.6
    c.text(8, 7.75, "neighbours: extra points above the honest score", 30, ORANGE, B, bold=True)
    for j, (n, v, bt) in enumerate((("no cleaning", 19.1, (1, 3)), ("simple\nchecker", 19.6, (2, 0)),
                                    ("smart: from\ncopies", 14.3, (3, 0)), ("smart: from\nneighbours", 7.9, (3, 1)))):
        x, a = 2.6 + j * 3.0, B * c.on(*bt)
        c.rect(x - 0.9, y0, 1.8, S * v * max(c.on(*bt), 0.02), ORANGE if j < 3 else GREEN, a, r=0.1)
        c.text(x, y0 + S * v + 0.35, f"+{v}", 34, INK, a, bold=True)
        c.text(x, y0 - 0.6, n, 23, SOFT, a)
    c.line([1.2, 12.9], [y0, y0], BLUE, B * c.on(1, 1), 4, z=6)
    c.text(13.1, y0, "honest: 37.9", 25, BLUE, B * c.on(1, 1), ha="left", bold=True)
    c.text(14.2, 6.2, "leaked: 56.9", 25, ORANGE, B * c.on(1, 2) , bold=True)
    c.text(14.2, 4.1, "after: 45.7\n= 37.9 + 7.9", 25, GREEN, B * c.on(4, 1), bold=True)
    D = c.page(5)
    c.text(6.2 + 1.0, 7.6, "neighbours", 30, ORANGE, D, bold=True)
    c.text(12.2, 7.6, "easy copies", 30, TEAL, D, bold=True)
    for r, (n, p, q, pc, qc) in enumerate((("no cleaning", "+19.1", "+59.9", INK, INK), ("simple checker", "+19.6", "+0.3", RED, GREEN),
                                           ("smart: from copies", "+14.3", "0", RED, GREEN),
                                           ("smart: from neighbours", "+7.9", "+19.4", GREEN, RED))):
        y = 6.1 - r * 1.25
        a = D * (c.on(5, 1) if r == 0 else c.on(5, 2) if r < 3 else c.on(5, 3))
        c.text(0.7, y + 0.5, n, 27, INK, D, ha="left", bold=True)
        for x, v, col, aa in ((7.2, p, pc, D), (12.2, q, qc, a)):
            c.rect(x - 1.6, y, 3.2, 1.05, CARD, aa, ec=col if r else LINE, lw=3, r=0.12)
            c.text(x, y + 0.52, v, 34, col, aa, bold=True)


@scene("c16", "15.  Why did we choose these models?",
       "Why these models? For the guessing, our main model is a random forest. It is 300 small trees that vote. It works "
       "well with many numbers, and needs little tuning.",
       "We also used a linear SVM, to double check. It went from 31.1 to 88.1 percent with easy copies. So a different "
       "model shows the same problem.",
       "For the smart checker, we used logistic regression, because it is simple, and we can see how it uses each clue.",
       "We do not say these are the best models. Our goal was not the highest score. Our goal was to measure the "
       "cheating.")
def c16(c):
    for j, (n, s, col, b) in enumerate((("Random forest", "main model\n\n37.9%  →  97.7%", BLUE, 0),
                                        ("Linear SVM", "double check\n\n31.1%  →  88.1%", TEAL, 1),
                                        ("Logistic\nregression", "the smart checker\n\n6 clues  →  1 score", PURPLE, 2))):
        x, a = 0.8 + j * 4.95, c.on(b, 1 if b == 0 else 0)
        c.rect(x, 3.0, 4.5, 4.3, CARD, a, ec=col, lw=5, r=0.3)
        c.text(x + 2.25, 6.3, n, 34, col, a, bold=True)
        c.text(x + 2.25, 4.45, s, 26, INK, a, bold=True)
    c.text(8, 1.95, "goal: measure the cheating, not get the highest score", 30, ORANGE, c.on(3, 2), bold=True)


@scene("c17", "16.  Two honest weak points",
       "A good project also tells its weak points. We have two important ones.",
       "One. We think the background helps the computer, because it stays the same in one video. But we did not test this.",
       "Two. In the cleaning test, the smart checkers had already used many of the same objects when they were built. "
       "Our grey remote is one of them.",
       "So their cleaning results may look a little better than they should. But the test of finding pairs used new "
       "objects, so it is not affected.")
def c17(c):
    a, b = c.on(1), c.on(2)
    for j, k in enumerate(("v7_18", "v7_22", "v7_24")):
        c.img(k, 0.9 + j * 2.35, 4.4, 2.2, a)
    c.text(4.35, 7.2, "1.  same background", 32, INK, c.on(0, 1), bold=True)
    c.text(4.35, 3.7, "our guess, not tested", 28, ORANGE, c.on(1, 2), bold=True)
    c.img("o46", 10.7, 4.15, 2.6, b, ec=ORANGE)
    c.text(12.0, 7.2, "2.  checker knew many objects", 32, INK, c.on(0, 1, 0.5), bold=True)
    c.text(12.0, 3.35, "cleaning results may be\na little too good", 28, ORANGE, c.on(3), bold=True)


@scene("c18", "17.  Say it in 4 sentences",
       "If sir asks you, here is the whole story in 4 sentences.",
       "One. We hide one object of each type, so the exam is always about a new object.",
       "Two. We keep 3,000 practice pictures fixed, and change only 150.",
       "Three. Easy copies push the score from 37.9 to 97.7, and neighbours push it to 56.9.",
       "Four. Checkers that catch copies miss neighbours, so it is safest to keep a whole video on one side.",
       "Thank you for watching, and good luck!")
def c18(c):
    A = c.page(0, 5)
    for j, (s, col) in enumerate((("Hide one object of each type", BLUE), ("Keep 3,000 fixed, change only 150", INK),
                                  ("37.9  →  97.7 with copies,  56.9 with neighbours", ORANGE),
                                  ("Keep a whole video on one side", GREEN))):
        a = A * c.on(j + 1)
        c.rect(1.3, 6.2 - j * 1.45, 13.4, 1.2, CARD, a, ec=col, lw=4, r=0.2)
        c.text(2.0, 6.8 - j * 1.45, f"{j + 1}.   {s}", 34, col, a, ha="left", bold=True)
    B = c.page(5)
    c.text(8, 7.0, "Good luck!", 60, BLUE, B, bold=True)
    c.img("o46", 6.2, 2.2, 3.6, B)


if __name__ == "__main__":
    check_numbers() if sys.argv[1] == "check" else m.main()
