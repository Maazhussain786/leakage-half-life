"""Narrated, animated explainer of the image module (CORe50 leakage half-life).

Run from image_module/ with the project venv:
    .venv/Scripts/python.exe report/video/make_video.py            # full build
    .venv/Scripts/python.exe report/video/make_video.py --stills   # one still per beat, for checking

Needs ffmpeg: set FFMPEG=<path to ffmpeg.exe> (or have imageio-ffmpeg importable).
Narration uses the Windows SAPI voice (System.Speech). All numbers come from
results/halflife/*.csv and paper_tables.md.
"""
import json
import os
import re
import subprocess
import sys
import textwrap
import wave
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, Polygon

W, H, FPS = 1280, 720, 24
NARR = os.path.join(HERE, "narration")
BUILD = os.path.join(HERE, "build")
OUT = os.path.join(HERE, "image_module_explained.mp4")
VOICE, RATE = "Microsoft David Desktop", 2
GAP_BETWEEN, LEAD, TAIL = 0.45, 0.7, 1.1

# ---------------------------------------------------------------- palette (dark mode, validated default slots)
BG = "#15171b"
PANEL = "#1f2228"
FG = "#efefef"
FG2 = "#9c9c9c"
GRID = "#33363d"
BLUE = "#338ced"      # test frames / copies-recall
ORANGE = "#e76624"    # leaked frames / neighbours
AQUA = "#00a888"      # copies
YELLOW = "#d28e05"
MAGENTA = "#e24d8b"
GREEN = "#0aac23"
VIOLET = "#9887ef"
RED = "#eb6263"
GREY = "#6b6f78"

plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
plt.rcParams["text.antialiased"] = True


def ffmpeg_exe():
    if os.environ.get("FFMPEG"):
        return os.environ["FFMPEG"]
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


# ---------------------------------------------------------------- speech text
SPEAK = [(r"CORe50", "core fifty"), (r"\bpHash\b", "P-hash"), (r"\bdHash\b", "D-hash"),
         (r"\bHOG\b", "hog"), (r"\bSSIM\b", "S.S.I.M."), (r"\bSVM\b", "S.V.M."),
         (r"\bHSV\b", "H.S.V."), (r"\bJPEG\b", "jay-peg"), (r"\bF1\b", "F-one"),
         (r"\bRQ", "research question "), (r"τ", "tau"), (r"mid-term", "mid term"),
         (r"\bvs\.?", "versus"), (r"−", "minus "), (r"%", " percent")]


def spoken(s):
    for a, b in SPEAK:
        s = re.sub(a, b, s)
    return s


# ---------------------------------------------------------------- drawing helpers
def E(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def P(t, s, d=0.6):
    return E((t - s) / d) if d > 0 else float(t >= s)


def lerp(a, b, p):
    return a + (b - a) * p


REF = json.load(open(os.path.join(HERE, "ref_durs.json")))   # segment lengths the in-beat delays were authored for


class Ctx:
    def __init__(self, ax, t, b, T, R, scale=None):
        self.ax, self.t, self.b, self.T, self.R = ax, t, b, T, R
        self.scale = scale or [1.0] * len(b)

    def p(self, beat, delay=0.0, d=0.6):
        return P(self.t, self.b[beat] + delay * self.scale[beat], d)

    def window(self, b0, b1=None, fade=0.45):
        """Alpha for a 'page' visible from beat b0 until beat b1 starts."""
        a = P(self.t, self.b[b0], fade) if b0 > 0 else P(self.t, 0, fade)
        if b1 is not None and b1 < len(self.b):
            a *= 1 - P(self.t, self.b[b1] - fade, fade)
        return a

    def text(self, x, y, s, size=18, c=FG, a=1.0, ha="center", va="center", w="normal", **k):
        if a > 0.01:
            self.ax.text(x, y, s, fontsize=size, color=c, alpha=min(a, 1), ha=ha, va=va,
                         fontweight=w, zorder=k.pop("z", 5), **k)

    def img(self, arr, x, y, w, h, a=1.0, border=None, lw=3, z=3):
        if a <= 0.01:
            return
        self.ax.imshow(arr, extent=(x, x + w, y, y + h), alpha=min(a, 1), zorder=z,
                       interpolation="bilinear", aspect="auto")
        if border:
            self.ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=border, lw=lw, alpha=min(a, 1), zorder=z + 1))

    def rect(self, x, y, w, h, fc, a=1.0, ec="none", lw=0, z=2, r=0.0):
        if a <= 0.01 or w <= 0 or h <= 0:
            return
        if r > 0:
            r = min(r, w / 2, h / 2)
            self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                             fc=fc, ec=ec, lw=lw, alpha=min(a, 1), zorder=z))
        else:
            self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, alpha=min(a, 1), zorder=z))

    def line(self, xs, ys, c=FG2, lw=2, a=1.0, ls="-", z=3):
        if a > 0.01:
            self.ax.plot(xs, ys, color=c, lw=lw, alpha=min(a, 1), ls=ls, zorder=z, solid_capstyle="round")

    def arrow(self, x0, y0, x1, y1, c=FG2, lw=2.5, a=1.0, z=4):
        if a > 0.01:
            self.ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                             arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, alpha=min(a, 1),
                                             mutation_scale=18))

    def bar_h(self, x, y, length, h, c, a=1.0, label=None, size=14, lc=FG):
        self.rect(x, y, length, h, c, a, r=0.04)
        if label is not None:
            self.text(x + length + 0.12, y + h / 2, label, size=size, c=lc, a=a, ha="left")

    def bar_v(self, x, y0, w, h, c, a=1.0, label=None, size=14, lc=FG):
        self.rect(x, y0, w, h, c, a, r=0.04)
        if label is not None:
            self.text(x + w / 2, y0 + h + 0.22, label, size=size, c=lc, a=a)

    def chip(self, x, y, s, c, a=1.0, size=14, w=None, h=0.5, k=0.14):
        w = w or (k * len(s) + 0.5)
        self.rect(x, y, w, h, PANEL, a, ec=c, lw=2, r=0.12)
        self.text(x + w / 2, y + h / 2, s, size=size, c=FG, a=a)
        return w


# ---------------------------------------------------------------- resources
R = {}


def frames(sess, obj):
    import cv2
    d = os.path.join(ROOT, "data", "raw", "core50_128x128", f"s{sess}", f"o{obj}")
    return [cv2.cvtColor(cv2.imread(os.path.join(d, f)), cv2.COLOR_BGR2RGB) for f in sorted(os.listdir(d))]


def load_resources():
    if R:
        return R
    import cv2
    import imagehash
    from PIL import Image
    from skimage.feature import hog
    from src import variants as V

    R["clip"] = frames(1, 22)                          # blue can, session 1
    R["sessions"] = [frames(s, 22)[0] for s in (1, 4, 7, 10)]
    R["classes"] = [frames(1, o)[3] for o in range(1, 51, 5)]
    R["cups_train"] = [frames(1, o)[0] for o in (41, 42, 43, 44)]
    R["cup_test"] = frames(1, 45)[0]
    R["other_obj"] = frames(1, 47)[0]
    test = R["clip"][0]
    bgr = cv2.cvtColor(test, cv2.COLOR_RGB2BGR)
    rng = np.random.default_rng(3)
    to = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    R["easy"] = [to(V.jpeg(bgr, 30)), to(V.brightness(bgr, 1.2)), to(V.downup(bgr, 64))]
    R["hard"] = [to(V.crop_resize(bgr, 0.8, rng)), to(cv2.flip(bgr, 1)),
                 to(V.jpeg(cv2.GaussianBlur(bgr, (0, 0), sigmaX=1.5, sigmaY=1.5), 50))]
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
    R["gray"] = gray
    _, hv = hog(gray / 255.0, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                block_norm="L2-Hys", visualize=True)
    R["hogvis"] = hv / hv.max()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [16, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    R["hist"] = hist / hist.sum()
    cols = []
    for hi in range(16):
        for si in range(4):
            for vi in range(4):
                c = np.uint8([[[hi * 180 / 16 + 5, si * 64 + 32, vi * 64 + 40]]])
                cols.append(cv2.cvtColor(c, cv2.COLOR_HSV2RGB)[0, 0] / 255)
    R["histcols"] = cols
    ph = lambda im: imagehash.phash(Image.fromarray(im), hash_size=8).hash
    R["ph_test"] = ph(test)
    R["ph_cmp"] = [ph(R["easy"][0]), ph(R["clip"][1]), ph(R["other_obj"])]
    return R


# ---------------------------------------------------------------- the scenes
SCENES = []


def scene(sid, title, segs):
    def deco(fn):
        SCENES.append(dict(id=sid, title=title, segs=segs, draw=fn))
        return fn
    return deco


# 1 ------------------------------------------------------------------------------------------
@scene("s01", "", [
    "This video explains the image module of our project, step by step, with the real numbers from our experiments.",
    "The question is simple. When a test image has a near-duplicate hiding in the training set, how much does that "
    "inflate accuracy? And do the usual duplicate audits actually catch it?",
])
def s01(c):
    R = c.R
    # scrolling film strip of the ten classes
    off = (c.t * 0.35) % 1.75
    for k in range(-1, 11):
        x = k * 1.75 - off
        c.img(R["classes"][k % 10], x, 3.35, 1.6, 1.6, a=0.55 * c.window(0))
    c.text(8, 7.75, "IMAGE MODULE  ·  MAAZ HUSSAIN (532844)  ·  SEECS, NUST", 14, FG2, c.window(0))
    c.text(8, 6.65, "Leakage Half-Life", 46, FG, c.window(0), w="bold")
    c.text(8, 5.75, "How long do neighbouring video frames leak into a classifier,", 22, FG2, c.window(0))
    c.text(8, 5.25, "and do near-duplicate audits catch them?", 22, FG2, c.window(0))
    a1, a2 = c.p(1, 0.6), c.p(1, 3.2)
    c.chip(2.2, 2.15, "1  How much does a near-duplicate inflate test accuracy?", BLUE, a1, 16, w=11.6, h=0.6)
    c.chip(2.2, 1.35, "2  Do duplicate audits actually remove it?", ORANGE, a2, 16, w=11.6, h=0.6)


# 2 ------------------------------------------------------------------------------------------
@scene("s02", "What is leakage?", [
    "A test set is supposed to contain new data, so that test accuracy tells us how the model will do in the real world.",
    "But if a copy of a test image is sitting in the training set, the model can simply remember it. Accuracy goes up, "
    "even though the model has not learned anything new. This is called leakage, and the extra accuracy is called inflation.",
    "The standard fix is an audit. Before training, we compare every test image with every training image, and remove "
    "training images that look like copies. A popular tool for this is the perceptual hash.",
    "But video data has a second kind of near-duplicate: the frame just before or just after a test frame. It is not an "
    "edited copy. It is a different photo, taken half a second later. So we ask: does the audit catch it, and how much "
    "does it help the model?",
])
def s02(c):
    R = c.R
    A = c.window(0)
    # boxes
    c.rect(0.6, 1.6, 5.9, 5.9, PANEL, A, r=0.15)
    c.text(3.55, 7.15, "TRAINING SET", 16, FG2, A, w="bold")
    c.rect(9.5, 1.6, 5.9, 5.9, PANEL, A, r=0.15)
    c.text(12.45, 7.15, "TEST SET", 16, FG2, A, w="bold")
    pool = R["classes"]
    for i in range(12):
        r_, k = divmod(i, 4)
        c.img(pool[(i * 3) % 10], 0.95 + k * 1.37, 5.3 - r_ * 1.45, 1.2, 1.2, a=A * 0.9)
    test = R["clip"][0]
    c.img(test, 10.0, 4.6, 1.9, 1.9, a=A, border=BLUE)
    c.text(10.95, 4.3, "test frame", 13, BLUE, A)
    for j, im in enumerate([pool[1], pool[7], pool[4]]):
        c.img(im, 12.3 + (j % 2) * 1.45, 4.9 - (j // 2) * 1.45 - (0 if j < 2 else 0), 1.25, 1.25, a=A * 0.9)
    c.img(pool[8], 10.3, 2.0, 1.25, 1.25, a=A * 0.9)
    # accuracy gauge (real numbers: clean 37.9, easy copy 97.7, after pHash audit 38.2, neighbour 0.5 s 56.9)
    p1, p2, p3 = c.p(1, 1.6, 1.4), c.p(2, 2.5, 1.2), c.p(3, 4.5, 1.4)
    acc = 37.9
    acc = lerp(acc, 97.7, p1)
    acc = lerp(acc, 38.2, p2)
    acc = lerp(acc, 56.9, p3)
    gx, gy, gh = 7.45, 1.9, 4.9
    c.rect(gx, gy, 1.1, gh, "#2a2d34", A, r=0.08)
    col = ORANGE if (p1 > 0 and p2 < 1) or p3 > 0 else BLUE
    c.rect(gx, gy, 1.1, gh * acc / 100, col, A, r=0.08)
    c.text(8.0, gy + gh + 0.35, f"{acc:.1f}%", 20, FG, A, w="bold")
    c.text(8.0, 1.45, "test accuracy", 13, FG2, A)
    # beat 1: a copy flies into training
    pc = c.p(1, 0.3, 1.2)
    if pc > 0:
        x = lerp(10.0, 4.75, pc)
        y = lerp(4.6, 1.85, pc)
        gone = c.p(2, 2.0, 0.7)
        c.img(R["easy"][0], x, y, 1.35, 1.35, a=pc * (1 - gone), border=ORANGE, z=6)
        c.text(x + 0.67, y - 0.2, "copy", 12, ORANGE, pc * (1 - gone))
    c.text(8.0, 7.85, "+59.9 points of inflation", 18, ORANGE, c.p(1, 3.0) * (1 - c.p(2, 2.5)), w="bold")
    # beat 2: audit scan
    ps = c.p(2, 0.4, 1.8)
    if 0 < ps < 1:
        sx = lerp(0.6, 6.5, ps)
        c.line([sx, sx], [1.7, 7.4], GREEN, 4, 0.9)
    c.text(3.55, 1.25, "audit: perceptual hash removes the copy", 15, GREEN, c.p(2, 1.8) * (1 - c.p(3, 0)))
    cx = c.p(2, 1.8, 0.4) * (1 - c.p(2, 2.4, 0.5))
    c.line([4.8, 6.0], [1.95, 3.1], RED, 5, cx)
    c.line([4.8, 6.0], [3.1, 1.95], RED, 5, cx)
    # beat 3: neighbour
    pn = c.p(3, 1.0, 1.4)
    if pn > 0:
        x = lerp(10.0, 4.75, pn)
        y = lerp(4.6, 1.85, pn)
        c.img(R["clip"][1], x, y, 1.35, 1.35, a=pn, border=ORANGE, z=6)
        c.text(x + 0.67, y - 0.2, "frame +0.5 s", 12, ORANGE, pn)
        q = c.p(3, 3.0)
        c.text(8.0, 7.85, "neighbour: caught by the audit?", 18, ORANGE, q, w="bold")


# 3 ------------------------------------------------------------------------------------------
CLASSES = ["plug adaptor", "mobile phone", "scissors", "light bulb", "can",
           "glass", "ball", "marker", "cup", "remote control"]


@scene("s03", "The data: CORe50", [
    "We use CORe50. It has 50 household objects in 10 classes: plug adaptors, phones, scissors, light bulbs, cans, "
    "glasses, balls, markers, cups and remote controls. Five objects per class.",
    "Each object is filmed by hand, in a 15 second video at 20 frames per second, in front of different backgrounds and "
    "lighting. These recordings are called sessions. We use four of them: sessions 1, 4, 7 and 10, at 128 by 128 pixels.",
    "From each video we keep every tenth frame. So two kept frames are exactly half a second apart, and each video "
    "gives 30 frames.",
    "50 objects, times 4 sessions, times 30 frames, gives 6,000 frames in total.",
])
def s03(c):
    R = c.R
    A = c.window(0, 1)
    for i in range(10):
        r_, k = divmod(i, 5)
        a = A * P(c.t, 0.4 + i * 0.45, 0.5)
        x, y = 1.3 + k * 2.8, 4.8 - r_ * 2.75
        c.img(R["classes"][i], x, y, 2.1, 2.1, a=a)
        c.text(x + 1.05, y - 0.3, CLASSES[i], 15, FG, a)
    c.text(8, 7.6, "50 objects  ·  10 classes  ·  5 objects per class", 20, FG2, A)
    # beat 1: sessions
    B = c.window(1, 2)
    for j, s in enumerate((1, 4, 7, 10)):
        a = B * c.p(1, 0.3 + j * 0.5)
        x = 1.0 + j * 3.6
        c.img(R["sessions"][j], x, 3.0, 3.0, 3.0, a=a)
        c.text(x + 1.5, 2.6, f"session {s}", 17, FG, a)
    c.text(8, 7.0, "same object, four sessions: different backgrounds and lighting", 20, FG2, B)
    c.text(8, 6.45, "15 s video  ·  20 frames per second  ·  128 × 128 pixels", 17, FG2, B)
    # beat 2-3: film strip
    C = c.window(2)
    for i in range(30):
        r_, k = divmod(i, 15)
        a = C * P(c.t, c.b[2] + 0.2 + i * 0.07, 0.3)
        x, y = 0.55 + k * 1.0, 5.6 - r_ * 1.55
        c.img(R["clip"][i], x, y, 0.92, 0.92, a=a)
        if k % 2 == 0:
            c.text(x + 0.46, y - 0.2, f"{i * 0.5:g} s", 10, FG2, a)
    c.text(8, 7.4, "keep every 10th frame  →  frames are 0.5 s apart  →  30 frames per video", 19, FG, C)
    pe = c.p(3, 0.2, 2.5)
    n = int(round(6000 * pe))
    D = c.window(3)
    c.text(8, 2.55, f"50 objects  ×  4 sessions  ×  30 frames  =  {n:,} frames", 26, FG, D, w="bold")


# 4 ------------------------------------------------------------------------------------------
@scene("s04", "Two kinds of near-duplicate", [
    "Now, the two kinds of near-duplicate. First, copies. A copy is the same test frame with a small edit applied.",
    "Easy edits are JPEG compression at quality 30, a brightness change of 15 to 25%, and shrinking to 64 pixels and "
    "back. They barely change the picture.",
    "Hard edits are an 80% crop, a horizontal flip, and blur followed by JPEG compression. The content is the same, but "
    "the pixels move.",
    "Second, neighbours. A neighbour is another frame from the same video. Here are frames half a second, one second, "
    "2.5, 5 and 10 seconds away. Same object, same background, same light, but the object has moved.",
    "And finally, the same object recorded in a different session, with a different background. This tells us how much "
    "of the leak comes from the object itself rather than the scene.",
])
def s04(c):
    R = c.R
    A = c.window(0)
    c.img(R["clip"][0], 0.7, 3.55, 2.9, 2.9, a=A, border=BLUE, lw=4)
    c.text(2.15, 6.8, "TEST FRAME", 18, BLUE, A, w="bold")
    P1 = c.window(1, 3)
    c.text(4.2, 7.55, "EASY COPIES", 18, AQUA, P1, ha="left", w="bold")
    for j, (im, lab) in enumerate(zip(R["easy"], ["JPEG quality 30", "brightness +20%", "down to 64 px and up"])):
        a = P1 * c.p(1, 0.3 + j * 1.3)
        x = 4.2 + j * 2.35
        c.img(im, x, 5.15, 2.0, 2.0, a=a, border=AQUA)
        c.text(x + 1.0, 4.85, lab, 13, FG, a)
    c.text(4.2, 4.2, "HARD COPIES", 18, YELLOW, P1 * c.p(2), ha="left", w="bold")
    for j, (im, lab) in enumerate(zip(R["hard"], ["80% crop", "horizontal flip", "blur + JPEG 50"])):
        a = P1 * c.p(2, 0.3 + j * 1.2)
        x = 4.2 + j * 2.35
        c.img(im, x, 1.8, 2.0, 2.0, a=a, border=YELLOW)
        c.text(x + 1.0, 1.5, lab, 13, FG, a)
    c.text(13.9, 5.0, "edited copies of\nthe SAME photo", 16, FG2, P1 * c.p(1, 4.0))
    P2 = c.window(3)
    c.text(4.2, 7.55, "NEIGHBOURS  (other frames of the same video)", 18, ORANGE, P2, ha="left", w="bold")
    for j, (fi, lab) in enumerate(zip([1, 2, 5, 10, 20], ["+0.5 s", "+1 s", "+2.5 s", "+5 s", "+10 s"])):
        a = P2 * c.p(3, 1.0 + j * 0.9)
        x = 4.2 + j * 2.3
        c.img(R["clip"][fi], x, 4.75, 2.0, 2.0, a=a, border=ORANGE)
        c.text(x + 1.0, 7.0, lab, 15, FG, a, w="bold")
    c.arrow(4.2, 4.4, 15.4, 4.4, FG2, 2, P2 * c.p(3, 1.0, 2.5))
    c.text(9.8, 4.05, "time in the same video  →", 13, FG2, P2 * c.p(3, 2.0))
    a = P2 * c.p(4, 0.3)
    c.img(R["sessions"][1], 4.2, 1.35, 2.0, 2.0, a=a, border=VIOLET)
    c.text(6.5, 2.65, "OTHER SESSION", 18, VIOLET, a, ha="left", w="bold")
    c.text(6.5, 2.0, "same can, recorded on another day, different background", 15, FG2, a, ha="left")


# 5 ------------------------------------------------------------------------------------------
@scene("s05", "Turning a frame into numbers", [
    "Classical machine learning needs numbers, so each frame becomes a feature vector.",
    "The first part is HOG, a histogram of oriented gradients. We convert the frame to grey, shrink it to 64 by 64 "
    "pixels, and measure the direction of edges in small cells. That gives 1,764 numbers describing shape.",
    "The second part is a colour histogram in HSV space, with 16 hue bins, 4 saturation bins and 4 value bins. That "
    "gives 256 numbers describing colour.",
    "Together, every frame becomes 2,020 numbers. On these we train two classifiers: a random forest with 300 trees, and "
    "a linear support vector machine.",
])
def s05(c):
    R = c.R
    A = c.window(0)
    c.img(R["clip"][0], 0.7, 4.6, 2.6, 2.6, a=A, border=BLUE)
    c.text(2.0, 4.25, "frame (128 px)", 14, FG2, A)
    pa = c.p(1, 0.2)
    c.arrow(3.4, 5.9, 4.0, 5.9, FG2, 2, pa)
    c.img(np.dstack([R["gray"]] * 3), 4.1, 4.6, 2.6, 2.6, a=pa)
    c.text(5.4, 4.25, "grey, 64 × 64", 14, FG2, pa)
    pb = c.p(1, 3.5)
    c.arrow(6.8, 5.9, 7.4, 5.9, FG2, 2, pb)
    c.img(np.dstack([R["hogvis"] ** 0.6] * 3) * np.array([0.25, 0.6, 1.0]), 7.5, 4.6, 2.6, 2.6, a=pb)
    c.text(8.8, 4.25, "HOG: edge directions", 14, BLUE, pb)
    c.text(5.4, 3.55, "7 × 7 blocks  ×  4 cells  ×  9 directions  =  1,764 numbers", 17, FG, c.p(1, 6.0))
    # histogram
    pc = c.p(2, 0.3, 1.5)
    hist = R["hist"]
    mx = hist.max()
    x0, wbar = 10.7, 4.9 / 256
    c.rect(10.6, 4.6, 5.1, 2.6, PANEL, c.p(2, 0.0), r=0.06)
    for i in range(256):
        if hist[i] > 0 and i / 256 <= pc:
            h = 2.3 * (hist[i] / mx) ** 0.5
            c.rect(x0 + i * wbar, 4.7, wbar, h, R["histcols"][i], 1.0)
    c.text(13.15, 4.25, "HSV colour histogram", 14, ORANGE, c.p(2))
    c.text(13.15, 3.55, "16 × 4 × 4 bins = 256 numbers", 17, FG, c.p(2, 3.0))
    # feature vector
    pd = c.p(3, 0.2, 1.2)
    L = 14.4
    c.rect(0.8, 2.25, L * 1764 / 2020 * pd, 0.55, BLUE, pd)
    c.rect(0.8 + L * 1764 / 2020 + 0.03, 2.25, L * 256 / 2020 * c.p(3, 1.2), 0.55, ORANGE, c.p(3, 1.2))
    c.text(0.8 + L * 1764 / 2020 / 2, 2.52, "HOG  1,764", 15, "white", c.p(3, 1.0), w="bold")
    c.text(0.8 + L * (1764 + 128) / 2020, 1.95, "colour 256", 13, ORANGE, c.p(3, 1.4))
    c.text(8, 3.05, "= 2,020 numbers per frame", 19, FG, c.p(3, 1.6), w="bold")
    c.text(8, 1.4, "classifiers:  random forest (300 trees)   ·   linear SVM", 18, FG2, c.p(3, 3.5))


# 6 ------------------------------------------------------------------------------------------
PAIRSIM = dict(  # from results/halflife/rq2_pair_similarity.csv (means over all audited pairs)
    copy=[0.011938, 0.019250, 0.963925, 0.783527, 0.465489, 0.967426],
    neigh=[0.371667, 0.363281, 0.749914, 0.815472, 0.297370, 0.279941],
    diff=[0.488055, 0.496707, 0.610911, 0.249673, 2.656332, 0.125727])


@scene("s06", "Pair detectors: is this pair a near-duplicate?", [
    "To audit, we need a pair detector: something that looks at two frames and decides whether they are near-duplicates.",
    "The classic tool is the perceptual hash. It turns each image into a 64 bit fingerprint. Two images are flagged as "
    "copies if at most 8 bits differ. This threshold, τ equals 8, comes from our mid-term study.",
    "Look at the fingerprints. On average, an easy copy differs in less than one bit. A frame half a second later "
    "differs in about 24 bits. A completely different object differs in about 31. So to the hash, a neighbour looks "
    "almost like a stranger.",
    "We also built a learned detector. For each pair it computes six scores: pHash and dHash distances, HOG cosine "
    "similarity, colour histogram intersection, chi-square distance, and SSIM. A logistic regression combines them, and "
    "its threshold is chosen to maximise F1 on validation pairs.",
    "Comparing every pair is expensive, so each frame only checks candidates: its 10 nearest frames by HOG and colour, "
    "plus its 10 nearest by hash.",
])
def s06(c):
    R = c.R
    A = c.window(0, 3)
    cols = [("test frame", R["clip"][0], R["ph_test"], BLUE),
            ("easy copy", R["easy"][0], R["ph_cmp"][0], AQUA),
            ("+0.5 s neighbour", R["clip"][1], R["ph_cmp"][1], ORANGE),
            ("different object", R["other_obj"], R["ph_cmp"][2], GREY)]
    for j, (lab, im, bits, col) in enumerate(cols):
        x = 0.5 + j * 3.85
        a = A * (P(c.t, 0.3 + j * 0.5, 0.5) if j < 2 else c.p(0, 0.3 + j * 0.5))
        c.img(im, x, 5.45, 1.6, 1.6, a=a, border=col)
        c.text(x + 1.7, 7.5, lab, 15, col, a, w="bold")
        pg = c.p(1, 1.0 + j * 0.4) * A
        cell = 0.2
        gx, gy = x + 1.8, 5.45
        for r_ in range(8):
            for k in range(8):
                on = bool(bits[r_, k])
                diff = j > 0 and on != bool(R["ph_test"][r_, k])
                fc = (RED if diff and c.p(2, 0.2 + j * 0.8) > 0.5 else (FG if on else "#2c2f36"))
                c.rect(gx + k * cell, gy + (7 - r_) * cell, cell - 0.03, cell - 0.03, fc, pg)
        if j > 0:
            nd = int((bits != R["ph_test"]).sum())
            c.text(x + 1.7, 4.95, f"this pair: {nd} of 64 bits differ", 14, FG, A * c.p(2, 0.2 + j * 0.8))
    # number line of average differing bits
    pl = c.p(1, 4.0) * A
    x0, x1, y = 1.5, 14.5, 2.6
    sc = lambda b: x0 + (x1 - x0) * b / 64
    c.line([x0, x1], [y, y], FG2, 2, pl)
    c.rect(x0, y - 0.25, sc(8) - x0, 0.5, GREEN, pl * 0.35)
    c.text(sc(4), y + 0.5, "τ = 8: flagged", 12, GREEN, pl)
    for b in (0, 8, 16, 32, 48, 64):
        c.line([sc(b), sc(b)], [y - 0.1, y + 0.1], FG2, 1.5, pl)
        c.text(sc(b), y - 0.4, str(b), 12, FG2, pl)
    c.text(8, 1.6, "average number of differing hash bits (all audited pairs)", 13, FG2, pl)
    for k, (v, col, lab) in enumerate([(0.76, AQUA, "easy copy 0.8"), (23.8, ORANGE, "neighbour 23.8"),
                                        (31.2, GREY, "different object 31.2")]):
        pk = c.p(2, 0.5 + k * 0.9) * A
        c.ax.add_patch(Circle((sc(v), y), 0.16, fc=col, ec=BG, lw=2, alpha=pk, zorder=6))
        c.text(sc(v) + (0.6 if k == 0 else 0.0), y + (0.55 if k == 2 else 1.05), lab, 14, col, pk, w="bold")
    # page B: six scores table
    B = c.window(3, 4)
    names = ["pHash distance (bits)", "dHash distance (bits)", "HOG cosine", "colour intersection",
             "colour chi-square", "SSIM"]
    c.text(3.0, 7.4, "pair score", 16, FG2, B, ha="left", w="bold")
    for j, (lab, col) in enumerate([("easy copy", AQUA), ("neighbour 0.5 s", ORANGE), ("different object", GREY)]):
        c.text(7.6 + j * 2.2, 7.4, lab, 15, col, B, w="bold")
    for i, nm in enumerate(names):
        a = B * c.p(3, 0.6 + i * 1.0)
        y = 6.7 - i * 0.72
        c.rect(2.8, y - 0.3, 10.0, 0.6, PANEL, a, r=0.08)
        c.text(3.0, y, nm, 15, FG, a, ha="left")
        for j, key in enumerate(["copy", "neigh", "diff"]):
            v = PAIRSIM[key][i]
            s = f"{v * 64:.1f}" if i < 2 else f"{v:.2f}"
            c.text(7.6 + j * 2.2, y, s, 16, FG, a)
    pb = c.p(3, 7.5)
    c.arrow(13.0, 4.9, 13.6, 4.9, FG2, 2.5, B * pb)
    c.rect(13.7, 4.1, 2.0, 1.6, PANEL, B * pb, ec=BLUE, lw=2, r=0.12)
    c.text(14.7, 5.15, "logistic", 15, FG, B * pb)
    c.text(14.7, 4.7, "regression", 15, FG, B * pb)
    c.text(8, 2.05, "threshold chosen to maximise F1 on validation pairs", 17, FG2, B * c.p(3, 9.5))
    # page C: candidates (schematic)
    C = c.window(4)
    rng = np.random.default_rng(7)
    pts = rng.normal(0, 1, (90, 2)) * [2.6, 1.6] + [8, 4.6]
    ctr = np.array([8, 4.6])
    d = np.linalg.norm(pts - ctr, axis=1)
    nn = np.argsort(d)[:10]
    other = rng.choice(np.setdiff1d(np.arange(90), nn), 10, replace=False)
    for i, (x, y) in enumerate(pts):
        if 1.5 < y < 7.6:
            col = BLUE if i in nn else (ORANGE if i in other else GREY)
            a = C * (c.p(4, 1.5) if i in nn else c.p(4, 3.5) if i in other else 1)
            if i in nn or i in other:
                c.line([ctr[0], x], [ctr[1], y], col, 1.5, a * 0.8)
            c.ax.add_patch(Circle((x, y), 0.09, fc=col if (i in nn and c.p(4, 1.5) > 0.5) or
                                  (i in other and c.p(4, 3.5) > 0.5) else GREY, alpha=C, zorder=5))
    c.ax.add_patch(Circle(tuple(ctr), 0.2, fc=FG, alpha=C, zorder=6))
    c.text(8, 7.6, "candidate pairs (schematic)", 16, FG2, C)
    c.text(1.0, 6.9, "10 nearest by HOG + colour", 16, BLUE, C * c.p(4, 1.5), ha="left", w="bold")
    c.text(1.0, 6.4, "10 nearest by hash", 16, ORANGE, C * c.p(4, 3.5), ha="left", w="bold")
    c.text(1.0, 5.9, "only these pairs are scored", 15, FG2, C * c.p(4, 5.0), ha="left")


# 7 ------------------------------------------------------------------------------------------
RQ1 = [("pHash, τ = 8 (mid-term)", 68.3, 3.3, 1), ("pHash, τ tuned on neighbours", 70.7, 20.2, 2),
       ("mid-term LR (frozen)", 86.6, 37.6, 2), ("LR trained on copies", 84.7, 37.8, 2),
       ("LR trained on neighbours", 73.4, 68.4, 3), ("LR trained on both", 93.5, 64.4, 3)]


@scene("s07", "RQ1: do copy detectors recognise neighbours?", [
    "Research question one. Do detectors built for copies also recognise neighbours? For each class, three objects train "
    "the detectors, one is used for validation, and one for testing.",
    "The mid-term hash rule finds 68.3% of copy pairs, but only 3.3% of neighbour pairs. Its average precision falls "
    "from 72.5 to 18.5, so it is not just a bad threshold. The ranking itself fails.",
    "Learned detectors trained on copies reach only about 38% of neighbours.",
    "If we train on neighbours instead, neighbour recall rises to 68.4%, but copy recall drops by 11 points. Training on "
    "both gets 93.5% of copies and 64.4% of neighbours, but neighbour precision falls to 60.9%. One detector struggles "
    "to do both jobs.",
    "Part of the problem happens even before scoring: candidate search proposes 93.8% of copy pairs, but only 73.3% of "
    "neighbour pairs.",
])
def s07(c):
    A = c.window(0, 1)
    for j, (lab, n, col) in enumerate([("train detectors", "3 objects / class", GREY),
                                       ("validation", "1 object / class", YELLOW),
                                       ("test", "1 object / class", BLUE)]):
        a = A * c.p(0, 2.0 + j * 1.0)
        x = 1.5 + j * 4.6
        c.rect(x, 4.2, 4.0, 2.0, PANEL, a, ec=col, lw=3, r=0.15)
        c.text(x + 2.0, 5.55, lab, 20, col, a, w="bold")
        c.text(x + 2.0, 4.85, n, 16, FG, a)
    c.text(8, 3.2, "positives: 1,200 copy pairs and 1,160 neighbour pairs (0.5 s)  ·  20,802 shared negatives", 16,
           FG2, A * c.p(0, 4.5))
    B = c.window(1)
    c.rect(1.0, 7.55, 0.35, 0.3, BLUE, B)
    c.text(1.5, 7.7, "recall on copy pairs", 15, FG, B, ha="left")
    c.rect(5.3, 7.55, 0.35, 0.3, ORANGE, B)
    c.text(5.8, 7.7, "recall on neighbour pairs (0.5 s)", 15, FG, B, ha="left")
    x0, S = 4.6, 7.2 / 100
    for i, (lab, rc, rn, beat) in enumerate(RQ1):
        y = 6.8 - i * 0.92
        a = B * c.p(beat, 0.3 + (i if beat == 2 else 0) * 0.5 - (1.5 if beat == 2 else 0) * 0)
        if beat == 3:
            a = B * c.p(3, 0.3 + (i - 4) * 4.5)
        if beat == 2:
            a = B * c.p(2, 0.2 + (i - 1) * 0.6)
        g = E(a)
        c.text(x0 - 0.15, y, lab, 14, FG, a, ha="right")
        c.bar_h(x0, y + 0.02, rc * S * g, 0.33, BLUE, a, f"{rc:.1f}", 13)
        c.bar_h(x0, y - 0.35, rn * S * g, 0.33, ORANGE, a, f"{rn:.1f}", 13)
    c.text(8.2, 1.45, "AP falls from 72.5 (copies) to 18.5 (neighbours) for the hash", 16, YELLOW,
           B * c.p(1, 6.0) * (1 - c.p(3, 0)))
    c.text(8.2, 1.45, "trained on both: neighbour precision only 60.9%", 16, YELLOW, B * c.p(3, 9.0))
    # candidate recall panel
    D = c.p(4, 0.3)
    c.rect(12.9, 2.2, 2.9, 5.1, PANEL, D, r=0.12)
    c.text(14.35, 6.95, "candidate search", 14, FG2, D, w="bold")
    for j, (v, col, lab) in enumerate([(93.8, BLUE, "copies"), (73.3, ORANGE, "neighbours")]):
        g = c.p(4, 0.6 + j * 0.5, 1.0)
        c.bar_v(13.3 + j * 1.2, 2.9, 0.85, 3.3 * v / 100 * g, col, D, f"{v:.1f}%", 13)
        c.text(13.72 + j * 1.2, 2.55, lab, 12, FG2, D)


# 8 ------------------------------------------------------------------------------------------
@scene("s08", "RQ2 design: block and buffer", [
    "Research question two: how long does a neighbour keep leaking? To measure this fairly we use a design we call block "
    "and buffer.",
    "Here is one video, 30 frames, half a second apart. At one end we take a test block of 5 consecutive frames.",
    "Then we skip a buffer gap, and take 5 more consecutive frames as the leaked block. These go into training.",
    "Because both are blocks, no leaked frame is ever closer than t seconds to any test frame. We try gaps of 0.5, 1, "
    "2.5, 5 and 10 seconds.",
    "In each of 10 seeds, one object per class is held out. Three of its videos give test blocks, which makes 150 test "
    "frames. The fourth video is the other-session source.",
    "Every training set has the same 300 frames per class from the other four objects, plus one leaked block per test "
    "video: 3,150 frames in total. Only the leaked block changes between conditions, so the size and class balance stay "
    "identical.",
    "The leaked block can be clean frames from other objects, easy copies, hard copies, a neighbour block at each gap, or "
    "the other session. Inflation is accuracy minus clean accuracy, and we bootstrap the test videos 1,000 times to get "
    "95% confidence intervals.",
])
def s08(c):
    R = c.R
    A = c.window(0, 4)
    cw, x0, y0 = 0.49, 0.65, 4.7
    # gap value (seconds): animate through the list during beat 3
    gaps = [0.5, 1, 2.5, 5, 10]
    if c.t < c.b[3] + 1.5:
        g = 0.5 if c.t < c.b[2] + 1.0 else 2.5
    else:
        k = int((c.t - c.b[3] - 1.5) / (1.6 * c.scale[3])) % 5
        g = gaps[k]
    lead = 4 + int(g / 0.5)
    for i in range(30):
        a = A * P(c.t, 0.5 + i * 0.05, 0.3)
        x = x0 + i * cw
        c.img(R["clip"][i], x, y0, cw - 0.04, cw - 0.04, a=a)
        role = None
        if i < 5 and c.p(1, 1.5) > 0:
            role = BLUE
        elif lead <= i < lead + 5 and c.p(2, 1.0) > 0:
            role = ORANGE
        elif 5 <= i < lead and c.p(2, 1.0) > 0:
            c.rect(x, y0, cw - 0.04, cw - 0.04, BG, A * 0.65, z=4)
        if role:
            c.rect(x - 0.01, y0 - 0.01, cw - 0.02, cw - 0.02, "none", A, ec=role, lw=3, z=5)
        if i % 4 == 0:
            c.text(x + cw / 2, y0 - 0.25, f"{i * 0.5:g}s", 10, FG2, a)
    c.text(x0 + 2.5 * cw, y0 + 0.95, "TEST BLOCK", 15, BLUE, A * c.p(1, 1.5), w="bold")
    c.text(x0 + 2.5 * cw, y0 + 1.4, "5 frames → test", 13, FG2, A * c.p(1, 1.5))
    pl = A * c.p(2, 1.0)
    lx = x0 + (lead + 2.5) * cw
    c.text(lx, y0 + 0.95, "LEAKED BLOCK", 15, ORANGE, pl, w="bold")
    c.text(lx, y0 + 1.4, "5 frames → training", 13, FG2, pl)
    # gap bracket
    gx0, gx1 = x0 + 5 * cw - 0.06, x0 + lead * cw - 0.02
    c.line([x0 + 4.5 * cw, x0 + 4.5 * cw, x0 + (lead + 0.5) * cw, x0 + (lead + 0.5) * cw],
           [y0 - 0.55, y0 - 0.75, y0 - 0.75, y0 - 0.55], YELLOW, 2.5, pl)
    c.text((x0 + 4.5 * cw + x0 + (lead + 0.5) * cw) / 2, y0 - 1.1, f"gap t = {g:g} s", 17, YELLOW, pl, w="bold")
    c.text(8, 2.4, "no leaked frame is ever closer than t to any test frame", 18, FG, A * c.p(3, 0.3))
    c.text(8, 7.5, "one video of the held-out object (30 frames, 0.5 s apart)", 17, FG2, A * c.p(0, 1.0))
    # page B: the four videos of the held-out object
    B = c.window(4, 5)
    for j in range(4):
        a = B * c.p(4, 0.3 + j * 0.6)
        y = 6.6 - j * 1.15
        sess = (1, 4, 7, 10)[j]
        c.img(R["sessions"][j], 0.9, y - 0.45, 0.9, 0.9, a=a)
        for i in range(20):
            col = PANEL
            if j < 3 and i < 5:
                col = BLUE
            elif j < 3 and 6 <= i < 11:
                col = ORANGE
            elif j == 3:
                col = VIOLET
            c.rect(2.1 + i * 0.36, y - 0.25, 0.3, 0.5, col, a * (0.9 if col != PANEL else 0.6), r=0.04)
        c.text(9.6, y, "test block + leaked block" if j < 3 else "other-session source", 15,
               FG if j < 3 else VIOLET, a, ha="left")
    c.text(8, 1.75, "× 10 classes  →  150 test frames per seed  ·  10 seeds", 19, FG, B * c.p(4, 3.0), w="bold")
    # page C: training composition + conditions
    C = c.window(5)
    pc = c.p(5, 0.4, 1.5)
    L = 13.0
    c.rect(1.4, 5.9, L * 3000 / 3150 * pc, 0.8, GREY, C, r=0.06)
    c.rect(1.4 + L * 3000 / 3150 + 0.04, 5.9, L * 150 / 3150 * c.p(5, 2.2), 0.8, ORANGE, C, r=0.04)
    c.text(1.4 + L * 3000 / 3150 / 2, 6.3, "shared: 300 frames per class × 10 = 3,000", 16, "white", C * c.p(5, 1.0),
           w="bold")
    c.text(14.6, 7.05, "leaked: 150", 15, ORANGE, C * c.p(5, 2.2), ha="right")
    c.text(8, 5.45, "training set = 3,150 frames in every condition", 18, FG, C * c.p(5, 4.0))
    conds = [("clean", GREY), ("easy copies", AQUA), ("hard copies", YELLOW), ("gap 0.5 s", ORANGE),
             ("gap 1 s", ORANGE), ("gap 2.5 s", ORANGE), ("gap 5 s", ORANGE), ("gap 10 s", ORANGE),
             ("other session", VIOLET)]
    x = 0.75
    for i, (s, col) in enumerate(conds):
        a = C * c.p(6, 0.3 + i * 0.35)
        w = c.chip(x, 4.15, s, col, a, 13, k=0.115, h=0.48)
        x += w + 0.12
    c.text(8, 3.1, "inflation  =  accuracy  −  clean accuracy", 22, FG, C * c.p(6, 5.0), w="bold")
    c.text(8, 2.35, "95% CI: 1,000 bootstrap resamples of the test videos", 17, FG2, C * c.p(6, 7.5))


# 9 ------------------------------------------------------------------------------------------
@scene("s09", "Why 37.9% is an honest baseline", [
    "First, the clean baseline. The random forest gets 37.9%, and the linear SVM 31.1%.",
    "That sounds low, but chance with 10 classes is 10%, and every test object is completely unseen in training. The "
    "model must recognise a new cup it has never seen, only from general shape and colour. So 37.9% is an honest "
    "baseline, almost four times chance, with lots of room to show leakage.",
])
def s09(c):
    R = c.R
    A = c.window(0)
    x0, L, y = 3.6, 11.0, 6.3
    for v in (0, 25, 50, 75, 100):
        c.line([x0 + L * v / 100] * 2, [4.6, 7.4], GRID, 1, A)
        c.text(x0 + L * v / 100, 4.35, f"{v}%", 12, FG2, A)
    for i, (lab, v, col, d) in enumerate([("chance (10 classes)", 10.0, GREY, 0.3),
                                          ("random forest", 37.9, BLUE, 1.2), ("linear SVM", 31.1, AQUA, 2.4)]):
        g = c.p(0, d, 1.0)
        yy = 7.0 - i * 0.8
        c.text(x0 - 0.15, yy, lab, 16, FG, A * c.p(0, d - 0.2), ha="right")
        c.bar_h(x0, yy - 0.25, L * v / 100 * g, 0.5, col, A * c.p(0, d - 0.2), f"{v * g:.1f}%", 16)
    B = c.p(1, 2.5)
    c.text(4.3, 3.55, "training: other cups", 16, FG2, B)
    for j, im in enumerate(R["cups_train"]):
        c.img(im, 1.4 + j * 1.5, 1.7, 1.35, 1.35, a=c.p(1, 2.5 + j * 0.3))
    c.arrow(7.6, 2.4, 9.0, 2.4, FG2, 2.5, c.p(1, 4.5))
    c.img(R["cup_test"], 9.3, 1.5, 1.75, 1.75, a=c.p(1, 4.5), border=BLUE)
    c.text(10.2, 3.55, "test: a NEW cup", 16, BLUE, c.p(1, 4.5), w="bold")
    c.text(13.6, 2.4, "37.9 / 10\n≈ 3.8 × chance", 20, YELLOW, c.p(1, 10.0), w="bold")


# 10 -----------------------------------------------------------------------------------------
RQ2 = [("clean", 37.9, None, GREY, 0, 0.3), ("easy\ncopies", 97.7, 59.9, AQUA, 1, 0.5),
       ("hard\ncopies", 74.7, 36.9, YELLOW, 1, 4.0), ("gap\n0.5 s", 56.9, 19.1, ORANGE, 2, 0.5),
       ("gap\n1 s", 54.0, 16.1, ORANGE, 3, 0.3), ("gap\n2.5 s", 48.9, 11.0, ORANGE, 3, 1.6),
       ("gap\n5 s", 49.7, 11.8, ORANGE, 3, 3.0), ("gap\n10 s", 48.8, 10.9, ORANGE, 3, 4.4),
       ("other\nsession", 40.0, 2.1, VIOLET, 4, 0.3)]
CURVE_RF = dict(pts=[(0.5, 19.1, 16.2, 21.9), (1, 16.1, 13.3, 19.4), (2.5, 11.0, 8.3, 13.7),
                     (5, 11.8, 8.8, 14.7), (10, 10.9, 8.5, 13.7)], c=11.1, a=14.8, h=0.59)
CURVE_SVM = dict(pts=[(0.5, 17.7, 14.5, 20.7), (1, 16.6, 13.5, 19.7), (2.5, 14.5, 11.6, 17.5),
                      (5, 14.3, 11.8, 17.3), (10, 14.1, 11.1, 17.3)], c=14.1, a=5.9, h=0.74)


@scene("s10", "RQ2 results: leakage halves, then plateaus", [
    "Now watch what each leaked block does to random forest accuracy.",
    "Easy copies push it to 97.7%, a jump of 59.9 points. Hard copies give 74.7%, which is plus 36.9.",
    "A neighbour block just half a second away gives 56.9%. That is plus 19.1 points, about a third of the easy copy "
    "boost, without any copy at all.",
    "At 1 second, plus 16.1. At 2.5 seconds, plus 11.0. At 5 seconds, plus 11.8. And at 10 seconds, still plus 10.9.",
    "The same object from another session gives only plus 2.1.",
    "We fit a decay curve: inflation equals a floor, c, plus a part that halves every h seconds. For the random forest, "
    "the half-life is 0.59 seconds, with a 95% interval of 0.34 to 1.04, and the floor is 11.1 points. The fit has an R "
    "squared of 0.97.",
    "So the leak halves within about half a second, but it does not go to zero. It stays around 11 points for the whole "
    "video. For the SVM, the half-life is 0.74 seconds, but its interval is wide, 0.27 to 5.17, and its floor is 14.1 "
    "points.",
])
def s10(c):
    A = c.window(0, 5)
    y0, S = 1.75, 5.4 / 100
    for v in (0, 25, 50, 75, 100):
        c.line([1.6, 15.6], [y0 + S * v] * 2, GRID, 1, A)
        c.text(1.4, y0 + S * v, f"{v}%", 12, FG2, A, ha="right")
    base = y0 + S * 37.9
    c.line([1.6, 15.6], [base, base], FG2, 1.5, A, ls="--", z=6)
    for i, (lab, v, inf, col, beat, d) in enumerate(RQ2):
        x = 2.0 + i * 1.5
        a = A * c.p(beat, d - 0.2)
        g = c.p(beat, d, 1.0)
        acc = lerp(37.9, v, g) if i > 0 else v * g
        c.bar_v(x, y0, 1.05, S * acc, col, a)
        c.text(x + 0.52, y0 - 0.42, lab, 12, FG, a)
        c.text(x + 0.52, y0 + S * acc + 0.22, f"{acc:.1f}", 13, FG, a)
        if inf is not None:
            c.text(x + 0.52, y0 + S * acc + 0.62, f"+{inf:.1f}", 14, col, A * c.p(beat, d + 1.0), w="bold")
    c.text(8.6, 7.7, "random forest accuracy (mean of 10 seeds) for each leaked block  ·  dashed line = clean 37.9%", 15, FG2, A)
    # page B: decay curve
    B = c.window(5)
    X0, X1, Y0, Y1 = 2.2, 14.6, 1.7, 7.0
    sx = lambda t: X0 + (X1 - X0) * t / 10.5
    sy = lambda v: Y0 + (Y1 - Y0) * v / 28
    for v in (0, 5, 10, 15, 20, 25):
        c.line([X0, X1], [sy(v)] * 2, GRID, 1, B)
        c.text(X0 - 0.15, sy(v), f"+{v}", 12, FG2, B, ha="right")
    for t in (0, 0.5, 1, 2.5, 5, 10):
        c.text(sx(t), Y0 - 0.3, f"{t:g}", 12, FG2, B)
    c.text((X0 + X1) / 2, Y0 - 0.7, "gap between test block and nearest leaked frame (s)", 13, FG2, B)
    c.text(X0 - 0.95, (Y0 + Y1) / 2, "inflation (points)", 13, FG2, B, rotation=90)
    c.text(8.4, 7.65, "inflation(t) = c + a · 2^(−t / h)", 20, FG, B * c.p(5, 0.5), w="bold")
    c.line([X0, X1], [sy(2.1)] * 2, VIOLET, 1.8, B * c.p(5, 0.8), ls=":")
    c.text(X1, sy(2.1) + 0.25, "other session +2.1", 12, VIOLET, B * c.p(5, 0.8), ha="right")

    def draw_curve(cv, col, pa, pdraw, label_pos):
        for (t, v, lo, hi) in cv["pts"]:
            c.line([sx(t)] * 2, [sy(lo), sy(hi)], col, 2, pa)
            c.ax.add_patch(Circle((sx(t), sy(v)), 0.11, fc=col, ec=BG, lw=2, alpha=pa, zorder=7))
        if pdraw > 0:
            ts = np.linspace(0.5, 0.5 + 9.5 * pdraw, 120)
            c.line([sx(t) for t in ts], [sy(cv["c"] + cv["a"] * 2 ** (-t / cv["h"])) for t in ts], col, 2.5, pa)
            ts0 = np.linspace(0, 0.5, 30)
            c.line([sx(t) for t in ts0], [sy(cv["c"] + cv["a"] * 2 ** (-t / cv["h"])) for t in ts0], col, 2,
                   pa * 0.35)

    draw_curve(CURVE_RF, ORANGE, B * c.p(5, 1.5), c.p(5, 3.0, 3.0), None)
    pf = B * c.p(5, 9.0)
    c.line([X0, X1], [sy(11.1)] * 2, ORANGE, 1.5, pf, ls="--")
    c.text(X1, sy(11.1) - 0.3, "RF floor c = 11.1  [8.7, 13.4]", 13, ORANGE, pf, ha="right", w="bold")
    ph = B * c.p(5, 5.5)
    c.rect(9.0, 5.4, 5.6, 1.4, PANEL, ph, ec=ORANGE, lw=2, r=0.12)
    c.text(11.8, 6.4, "RF half-life h = 0.59 s", 17, ORANGE, ph, w="bold")
    c.text(11.8, 5.85, "95% CI 0.34 – 1.04  ·  R² = 0.97", 14, FG, ph)
    ps = B * c.p(6, 6.0)
    draw_curve(CURVE_SVM, BLUE, ps, c.p(6, 6.5, 2.0), None)
    c.text(X1, sy(14.1) + 0.3, "SVM: h = 0.74 s [0.27, 5.17], floor 14.1", 13, BLUE, ps, ha="right", w="bold")


# 11 -----------------------------------------------------------------------------------------
CAT = [("plug adaptor", 42.7, 12.7), ("mobile phone", 51.3, 14.0), ("scissors", 45.3, 22.7),
       ("light bulb", 56.7, 10.0), ("can", 9.3, 28.7), ("glass", 21.3, 11.3), ("ball", 22.0, 32.7),
       ("marker", 31.3, 29.3), ("cup", 30.0, 24.7), ("remote control", 68.7, 4.7)]


@scene("s11", "A closer look at who benefits", [
    "The same pattern appears inside a single condition. With a 0.5 second gap, the test frame nearest the leaked block "
    "gains 29.0 points, the next one 22.7, and frames further away 14.0 to 15.7.",
    "Harder classes benefit more. Cans, with only 9.3% clean accuracy, gain 28.7 points, while remote controls, already "
    "at 68.7%, gain only 4.7. Across the 10 classes the rank correlation between clean accuracy and inflation is −0.62.",
    "Glass is the exception: its inflation falls from 11.3 points at half a second to just 2.0 at 10 seconds.",
])
def s11(c):
    R = c.R
    A = c.window(0, 1)
    vals = [15.7, 14.0, 14.0, 22.7, 29.0]   # test frames from far edge (left) to the edge nearest the leak
    dist = ["2.5 s", "2 s", "1.5 s", "1 s", "0.5 s"]
    y0 = 2.6
    for j in range(5):
        x = 2.0 + j * 1.7
        a = A * c.p(0, 0.5 + j * 0.2)
        c.img(R["clip"][4 - j], x, y0 - 1.5, 1.4, 1.4, a=a, border=BLUE)
        g = c.p(0, 3.0 + (4 - j) * 0.6, 1.0)
        c.bar_v(x + 0.2, y0, 1.0, 0.17 * vals[j] * g, BLUE, a)
        c.text(x + 0.7, y0 + 0.17 * vals[j] * g + 0.3, f"+{vals[j] * g:.1f}", 15, FG, a * c.p(0, 3.0))
        c.text(x + 0.7, y0 - 1.75, dist[j], 12, FG2, a)
    for j in range(3):
        c.img(R["clip"][5 + j], 10.8 + j * 1.5, y0 - 1.5, 1.35, 1.35, a=A * c.p(0, 1.5), border=ORANGE)
    c.text(12.3, y0 + 0.3, "leaked block →", 16, ORANGE, A * c.p(0, 1.5), w="bold")
    c.text(5.5, 7.6, "inflation per test-frame position (RF, gap 0.5 s)", 16, FG2, A)
    # category scatter
    B = c.window(1)
    X0, X1, Y0, Y1 = 2.4, 14.6, 1.8, 7.1
    sx = lambda v: X0 + (X1 - X0) * v / 75
    sy = lambda v: Y0 + (Y1 - Y0) * v / 36
    for v in (0, 10, 20, 30):
        c.line([X0, X1], [sy(v)] * 2, GRID, 1, B)
        c.text(X0 - 0.15, sy(v), f"+{v}", 12, FG2, B, ha="right")
    for v in (0, 25, 50, 75):
        c.text(sx(v), Y0 - 0.3, f"{v}%", 12, FG2, B)
    c.text((X0 + X1) / 2, Y0 - 0.7, "clean accuracy of the class (RF)", 13, FG2, B)
    c.text(X0 - 1.0, (Y0 + Y1) / 2, "inflation at 0.5 s", 13, FG2, B, rotation=90)
    for i, (nm, cl, inf) in enumerate(CAT):
        a = B * c.p(1, 0.4 + i * 0.25)
        hl = nm in ("can", "remote control") and c.p(1, 2.5) > 0.5
        hg = nm == "glass" and c.p(2, 0.2) > 0.5
        col = YELLOW if hl else (RED if hg else BLUE)
        c.ax.add_patch(Circle((sx(cl), sy(inf)), 0.14, fc=col, ec=BG, lw=2, alpha=a, zorder=7))
        left = nm == "plug adaptor"
        c.text(sx(cl) + (-0.22 if left else 0.22), sy(inf) + 0.25, nm, 12, col if (hl or hg) else FG2, a,
               ha="right" if left else "left")
    c.text(11.5, 6.6, "Spearman ρ = −0.62  (p = 0.054)", 17, YELLOW, B * c.p(1, 9.0), w="bold")
    pg = B * c.p(2, 0.5)
    c.rect(9.0, 2.2, 5.8, 1.5, PANEL, pg, ec=RED, lw=2, r=0.12)
    c.text(11.9, 3.2, "glass: +11.3 at 0.5 s  →  +2.0 at 10 s", 15, RED, pg, w="bold")
    c.text(11.9, 2.65, "transparent: background shows through", 13, FG2, pg)


# 12 -----------------------------------------------------------------------------------------
RQ3 = [("easy copies", 59.9, [0.3, -0.1, 19.4]), ("hard copies", 36.9, [20.1, 8.2, 5.4]),
       ("gap 0.5 s", 19.1, [19.6, 14.3, 7.9]), ("gap 1 s", 16.1, [16.5, 13.5, 7.7]),
       ("gap 10 s", 10.9, [11.2, 10.2, 5.7]), ("other session", 2.1, [2.0, 1.7, 3.3])]
AUD = [("no audit", GREY), ("pHash τ = 8", AQUA), ("mid-term LR", BLUE), ("LR on neighbours", MAGENTA)]


@scene("s12", "RQ3: do audits remove the leak?", [
    "Research question three: if we run an audit before training, how much of this inflation does it remove? The audit "
    "compares every leaked frame with every test frame, and replaces anything it links with a clean frame of the same "
    "class. Then we retrain.",
    "The hash audit removes 99.6% of the easy copy inflation. Almost perfect.",
    "But at a 0.5 second gap, it removes nothing. Inflation is 19.1 before and 19.6 after. For every neighbour gap, it "
    "removes at most 2.3%.",
    "The mid-term learned detector removes all of the easy copy inflation, but only 25% at 0.5 seconds. The detector "
    "trained on neighbours removes the most neighbour inflation, 58.7% at 0.5 seconds and 48.2% at 10 seconds, but it "
    "lets 19.4 points of easy copy inflation through. No detector handles both.",
    "We also traced individual harmful leaks: test frames that were wrong with clean training and right with leaky "
    "training. At 0.5 seconds there are 323. The hash audit misses 95.7% of them, the mid-term detector 74.0%, and the "
    "neighbour detector 45.8%. In the other-session case, all 126 are missed by every detector.",
])
def s12(c):
    R = c.R
    A = c.window(0, 1)
    for i in range(5):
        a = A * c.p(0, 0.5 + i * 0.15)
        px = lerp(1.2, 6.2, c.p(0, 3.5, 1.5))
        fl = i in (0, 1, 3) and c.p(0, 6.0) > 0.5
        im = R["clip"][1 + i] if not (fl and c.p(0, 7.5) > 0.5) else R["classes"][(i * 3) % 10]
        c.img(im, px + i * 0.05, 6.3 - i * 1.0, 0.9, 0.9, a=a, border=(RED if fl and c.p(0, 7.5) <= 0.5 else
                                                                    (GREY if fl else ORANGE)))
    c.rect(7.6, 2.6, 3.4, 3.6, PANEL, A * c.p(0, 1.0), ec=GREEN, lw=3, r=0.15)
    c.text(9.3, 5.4, "AUDIT", 22, GREEN, A * c.p(0, 1.0), w="bold")
    c.text(9.3, 4.6, "compare every leaked\nframe with every\ntest frame", 14, FG, A * c.p(0, 1.0))
    c.text(8.0, 1.6, "linked frames → swapped for clean frames of the same class", 16, FG2, A * c.p(0, 7.5))
    c.arrow(11.2, 4.4, 12.6, 4.4, FG2, 2.5, A * c.p(0, 9.0))
    c.text(14.1, 4.4, "retrain\nrandom forest", 16, FG, A * c.p(0, 9.0))
    # page B: grouped bars
    B = c.window(1, 4)
    y0, S = 1.9, 5.0 / 60
    for v in (0, 20, 40, 60):
        c.line([1.4, 15.7], [y0 + S * v] * 2, GRID, 1, B)
        c.text(1.25, y0 + S * v, f"+{v}", 12, FG2, B, ha="right")
    for k, (lab, col) in enumerate(AUD):
        c.rect(2.0 + k * 3.4, 7.6, 0.3, 0.28, col, B)
        c.text(2.45 + k * 3.4, 7.74, lab, 14, FG, B, ha="left")
    for g_, (lab, before, after) in enumerate(RQ3):
        gx = 1.65 + g_ * 2.35
        c.text(gx + 0.95, y0 - 0.35, lab, 13, FG, B)
        vals = [before] + after
        for k, v in enumerate(vals):
            if k == 0:
                a = c.p(1, 0.2 + g_ * 0.15)
            elif k == 1:
                a = c.p(1, 1.5) if g_ == 0 else c.p(2, 0.3 + (g_ - 1) * 0.4)
            else:
                a = c.p(3, 0.3 + (k - 2) * 6.0)
            a *= B
            h = S * max(v, 0) * E(a)
            c.bar_v(gx + k * 0.48, y0, 0.42, h, AUD[k][1], a)
            show = k == 0 or (g_, k) in {(0, 1), (2, 1), (2, 3), (0, 3), (4, 3), (2, 2), (0, 2)}
            if show:
                c.text(gx + k * 0.48 + 0.21, y0 + h + 0.2, f"{v:+.1f}", 10, FG, a)
    c.text(8.6, 7.05, "99.6% of the copy inflation removed", 17, AQUA, B * c.p(1, 2.0) * (1 - c.p(2, 0)), w="bold")
    c.text(8.6, 7.05, "neighbour inflation: none removed by the hash", 17, ORANGE, B * c.p(2, 2.0) * (1 - c.p(3, 0)),
           w="bold")
    c.text(8.6, 7.05, "no single detector removes both", 17, MAGENTA, B * c.p(3, 12.0), w="bold")
    # page C: harmful leaks
    C = c.window(4)
    n, miss = 323, [round(0.957 * 323), round(0.740 * 323), round(0.458 * 323)]
    step = (c.t - c.b[4]) / c.scale[4]
    det = 0 if step < 9.5 else (1 if step < 11.5 else 2)
    shown_miss = miss[det] if step > 7.0 else 0
    cols_ = 19
    for i in range(n):
        r_, k = divmod(i, cols_)
        a = C * P(c.t, c.b[4] + 0.5 + i * 0.008, 0.3)
        col = RED if i < shown_miss else GREEN if step > 7.0 else BLUE
        c.ax.add_patch(Circle((1.2 + k * 0.33, 7.0 - r_ * 0.33), 0.12, fc=col, alpha=a, zorder=5))
    c.text(4.2, 1.15, "323 harmful leaks at gap 0.5 s", 16, FG, C * c.p(4, 2.0) * (1 - c.p(4, 7.0, 0.4)), w="bold")
    c.text(4.2, 1.15, "red = missed by " + ["pHash τ = 8", "mid-term LR", "LR on neighbours"][det], 16, RED,
           C * c.p(4, 7.2, 0.4), w="bold")
    for j, (lab, v, col) in enumerate([("pHash τ = 8", 95.7, AQUA), ("mid-term LR", 74.0, BLUE),
                                       ("LR on neighbours", 45.8, MAGENTA)]):
        a = C * c.p(4, 7.5 + j * 2.0)
        y = 6.6 - j * 1.1
        c.text(8.4, y + 0.35, f"missed by {lab}", 15, col, a, ha="left", w="bold")
        c.bar_h(8.4, y - 0.3, 6.0 * v / 100 * E(a), 0.4, RED, a, f"{v:.1f}%", 15)
    c.rect(8.3, 1.6, 7.3, 1.3, PANEL, C * c.p(4, 14.5), ec=VIOLET, lw=2, r=0.12)
    c.text(11.95, 2.25, "other session: 126 harmful leaks, 100% missed by all three", 14, VIOLET,
           C * c.p(4, 14.5), w="bold")


# 13 -----------------------------------------------------------------------------------------
@scene("s13", "Error analysis: why neighbours slip through", [
    "Why do neighbours slip through? Look at the hash distance. An easy copy differs in under 1 bit, with an SSIM of "
    "0.97. A neighbour half a second later differs in 23.8 bits, with SSIM 0.28. A different object: 31.2 bits, SSIM "
    "0.13. By these scores, a neighbour sits much closer to a stranger than to a copy.",
    "Hard copies have their own blind spot. The hash catches 100% of JPEG, resize and blur copies, and 98.8% of "
    "brightness changes, but none of the crops or flips, because those move the low-frequency pattern the hash is "
    "built on.",
    "And where does the 11 point floor come from? At 10 seconds, HOG shape similarity is 0.65, close to 0.61 for "
    "different objects. But colour overlap is still 0.54, compared to 0.25 for different objects and 0.18 for the same "
    "object in another session. Within one video, the background and lighting don't change. That is our best "
    "explanation for the floor, but we did not test it directly, and glass does not fit it.",
])
def s13(c):
    A = c.window(0, 1)
    y0, S = 1.9, 5.0 / 64
    c.text(8, 7.6, "mean pHash bits that differ (of 64)", 16, FG2, A)
    c.rect(1.4, y0, 14.2, S * 8, GREEN, A * 0.18)
    c.text(15.5, y0 + S * 8 + 0.2, "τ = 8: flagged as copy", 13, GREEN, A, ha="right")
    items = [("easy copy", 0.76, 0.97, AQUA), ("hard copy", 18.3, 0.45, YELLOW),
             ("neighbour 0.5 s", 23.8, 0.28, ORANGE), ("different object", 31.2, 0.13, GREY)]
    for i, (lab, v, ss, col) in enumerate(items):
        a = A * c.p(0, 0.5 + i * 2.5)
        x = 2.3 + i * 3.4
        g = E(c.p(0, 0.5 + i * 2.5, 1.0))
        c.bar_v(x, y0, 1.6, max(S * v * g, 0.04), col, a)
        c.text(x + 0.8, y0 + S * v * g + 0.3, f"{v * g:.1f} bits", 16, FG, a, w="bold")
        c.text(x + 0.8, y0 + S * v * g + 0.8, f"SSIM {ss:.2f}", 13, FG2, a)
        c.text(x + 0.8, y0 - 0.35, lab, 14, col, a, w="bold")
    # page B: per-edit catch rate
    B = c.window(1, 2)
    edits = [("JPEG q30", 100.0), ("down-up 64", 100.0), ("blur + JPEG", 100.0), ("brightness", 98.8),
             ("80% crop", 0.0), ("horizontal flip", 0.0)]
    c.text(8, 7.6, "share of copies the pHash rule catches, by edit (mid-term test split)", 16, FG2, B)
    for i, (lab, v) in enumerate(edits):
        a = B * c.p(1, 0.4 + i * 0.6)
        y = 6.7 - i * 0.85
        c.text(5.3, y, lab, 16, FG, a, ha="right")
        col = AQUA if v > 50 else RED
        c.bar_h(5.5, y - 0.25, max(8.5 * v / 100 * E(a), 0.05), 0.5, col, a, f"{v:.1f}%", 15)
    c.text(8, 1.45, "crops and flips move the low-frequency pattern the hash encodes", 16, YELLOW,
           B * c.p(1, 7.0))
    # page C: the floor
    C = c.window(2)
    y0, S = 2.0, 4.6
    c.text(8, 7.6, "similarity of a leaked frame 10 s away, compared with other kinds of pair", 16, FG2, C)
    groups = [("neighbour 10 s", 0.654, 0.541, ORANGE), ("different object", 0.611, 0.250, GREY),
              ("same object, other session", 0.605, 0.182, VIOLET)]
    c.rect(2.0, 6.85, 0.3, 0.28, "#8fb8e8", C)
    c.text(2.45, 7.0, "HOG (shape) cosine", 14, FG, C, ha="left")
    c.rect(6.3, 6.85, 0.3, 0.28, YELLOW, C)
    c.text(6.75, 7.0, "colour histogram overlap", 14, FG, C, ha="left")
    for i, (lab, hg, co, col) in enumerate(groups):
        x = 2.4 + i * 3.3
        a1 = C * c.p(2, 1.0 + i * 1.2)
        a2 = C * c.p(2, 4.0 + i * 1.5)
        c.bar_v(x, y0, 1.1, S * hg * E(a1), "#8fb8e8", a1, f"{hg:.2f}", 14)
        c.bar_v(x + 1.2, y0, 1.1, S * co * E(a2), YELLOW, a2, f"{co:.2f}", 14)
        c.text(x + 1.15, y0 - 0.35, lab, 13, col, C, w="bold")
    pb = C * c.p(2, 11.0)
    c.rect(12.4, 3.4, 3.4, 3.0, PANEL, pb, ec=YELLOW, lw=2, r=0.12)
    c.text(14.1, 5.6, "same video =", 15, FG, pb)
    c.text(14.1, 5.1, "same background", 15, YELLOW, pb, w="bold")
    c.text(14.1, 4.6, "and lighting", 15, YELLOW, pb, w="bold")
    c.text(14.1, 3.9, "(hypothesis, untested)", 12, FG2, pb)


# 14 -----------------------------------------------------------------------------------------
@scene("s14", "What we found", [
    "So, what did we find? One: frames half a second from a test frame inflate accuracy by 19 points, without being "
    "copies.",
    "Two: that leak halves in about 0.59 seconds, then levels off at about 11 points for the rest of the video.",
    "Three: a perceptual hash audit removes 99.6% of copy inflation, but none of the neighbour inflation, and no single "
    "detector removes both.",
    "The practical lesson: audits should be reported with the kinds of near-duplicate they were tested on. And for "
    "grouped data like video, split by video or session before training, rather than trying to clean afterwards. Moving "
    "the leak to another session removed almost all of it.",
    "Limitations: we used one data set, classical features, edits we chose ourselves, and 10 seeds. The SVM half-life "
    "is uncertain, and the background explanation is untested.",
])
def s14(c):
    A = c.window(0, 3)
    cards = [("+19.1", "points from frames\n0.5 s away (no copy)", ORANGE),
             ("0.59 s", "half-life, then an\n11-point floor", YELLOW),
             ("99.6% vs 0%", "of copy vs neighbour\ninflation removed by pHash", AQUA)]
    for i, (big, small, col) in enumerate(cards):
        a = A * c.p(i, 0.3)
        x = 0.8 + i * 5.0
        c.rect(x, 2.6, 4.5, 4.4, PANEL, a, ec=col, lw=3, r=0.2)
        c.text(x + 2.25, 6.3, f"{i + 1}", 18, FG2, a, w="bold")
        c.text(x + 2.25, 5.1, big, 34 if i < 2 else 28, col, a, w="bold")
        c.text(x + 2.25, 3.6, small, 16, FG, a)
    B = c.window(3, 4)
    c.text(8, 6.6, "Practical lessons", 26, FG, B, w="bold")
    c.chip(2.0, 5.0, "Report which kinds of near-duplicate an audit was tested on", GREEN, B * c.p(3, 0.5), 17,
           w=12.0, h=0.8)
    c.chip(2.0, 3.8, "For video (grouped data): split by video or session, do not clean afterwards", GREEN,
           B * c.p(3, 5.0), 17, w=12.0, h=0.8)
    c.text(8, 2.7, "other session: +2.1 points instead of +19.1", 17, VIOLET, B * c.p(3, 10.0))
    C = c.window(4)
    c.text(8, 6.8, "Limitations", 26, FG, C, w="bold")
    for i, s in enumerate(["one data set (CORe50) and classical features (HOG + colour)",
                           "edits chosen by us; no human-labelled pairs",
                           "10 seeds; the SVM half-life CI is wide (0.27–5.17 s)",
                           "background explanation of the floor is untested"]):
        c.text(2.2, 5.6 - i * 0.85, "•  " + s, 18, FG, C * c.p(4, 0.4 + i * 1.6), ha="left")


# 15 -----------------------------------------------------------------------------------------
@scene("s15", "", ["That is the image module. Thank you for watching."])
def s15(c):
    R = c.R
    A = c.window(0)
    for j, fi in enumerate([0, 1, 2, 5, 10, 20]):
        c.img(R["clip"][fi], 1.6 + j * 2.2, 2.0, 1.9, 1.9, a=A * P(c.t, 0.2 + j * 0.15, 0.4),
              border=BLUE if j == 0 else ORANGE)
    c.text(8, 6.3, "Copies are not the only near-duplicates.", 30, FG, A, w="bold")
    c.text(8, 5.4, "Neighbouring frames leak too, and copy audits miss them.", 20, FG2, A)
    c.text(8, 4.6, "Image module  ·  Maaz Hussain (532844)  ·  CS-245 Machine Learning, SEECS NUST", 15, FG2, A)


# ---------------------------------------------------------------- pipeline
def tts():
    os.makedirs(NARR, exist_ok=True)
    jobs = []
    for s in SCENES:
        for i, seg in enumerate(s["segs"]):
            path = os.path.join(NARR, f"{s['id']}_{i}.wav")
            txt_path = path[:-4] + ".txt"
            text = spoken(seg)
            if os.path.exists(path) and os.path.exists(txt_path) and open(txt_path, encoding="utf-8").read() == text:
                continue
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)
            jobs.append({"text": text, "path": path})
    if not jobs:
        return
    jf = os.path.join(NARR, "jobs.json")
    with open(jf, "w", encoding="utf-8") as f:
        json.dump(jobs, f)
    ps = f"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('{VOICE}')
$s.Rate = {RATE}
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$jobs = Get-Content -Raw -Encoding UTF8 '{jf}' | ConvertFrom-Json
foreach ($j in $jobs) {{ $s.SetOutputToWaveFile($j.path, $fmt); $s.Speak($j.text); }}
$s.SetOutputToNull()
"""
    psf = os.path.join(NARR, "tts.ps1")
    with open(psf, "w", encoding="utf-8-sig") as f:
        f.write(ps)
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", psf], check=True)


def wav_dur(path):
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def timeline():
    """Beat start times and total length per scene; also writes each scene's audio track."""
    os.makedirs(BUILD, exist_ok=True)
    plans = []
    for s in SCENES:
        beats, t, chunks = [], LEAD, []
        params = None
        for i in range(len(s["segs"])):
            p = os.path.join(NARR, f"{s['id']}_{i}.wav")
            with wave.open(p) as w:
                params = w.getparams()
                data = w.readframes(w.getnframes())
            beats.append(t)
            d = wav_dur(p)
            chunks.append((t, data))
            t += d + GAP_BETWEEN
        T = t - GAP_BETWEEN + TAIL
        rate, width = params.framerate, params.sampwidth
        buf = bytearray(int(T * rate) * width)
        for st, data in chunks:
            o = int(st * rate) * width
            buf[o:o + len(data)] = data[:len(buf) - o]
        with wave.open(os.path.join(BUILD, f"{s['id']}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(width)
            w.setframerate(rate)
            w.writeframes(bytes(buf))
        durs = [wav_dur(os.path.join(NARR, f"{s['id']}_{i}.wav")) for i in range(len(s["segs"]))]
        scale = [d / REF.get(f"{s['id']}_{i}", d) for i, d in enumerate(durs)]
        plans.append(dict(id=s["id"], beats=beats, T=T, durs=durs, scale=scale))
    return plans


def subtitle_at(scene_def, plan, t):
    for i, (b, d) in enumerate(zip(plan["beats"], plan["durs"])):
        if b <= t < b + d + GAP_BETWEEN:
            sents = re.split(r"(?<=[.?!:])\s+", scene_def["segs"][i])
            total = sum(len(x) for x in sents)
            acc = 0
            for snt in sents:
                st = b + d * acc / total
                acc += len(snt)
                if t < b + d * acc / total + 0.05:
                    return snt[:1].upper() + snt[1:]
            return sents[-1]
    return ""


def render_frame(fig, ax, sd, plan, t, gstart, gtotal):
    ax.cla()
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 16, 9, fc=BG, zorder=0))
    c = Ctx(ax, t, plan["beats"], plan["T"], load_resources(), plan["scale"])
    sd["draw"](c)
    if sd["title"]:
        c.text(0.45, 8.5, sd["title"], 22, FG, P(t, 0, 0.4), ha="left", w="bold")
        c.line([0.45, 1.6], [8.12, 8.12], BLUE, 3, P(t, 0.1, 0.5))
    # subtitles
    sub = subtitle_at(sd, plan, t)
    if sub:
        lines = textwrap.wrap(sub, 105)[:3]
        hgt = 0.32 * len(lines) + 0.25
        c.rect(0.4, 0.22, 15.2, hgt, "#000000", 0.55, r=0.1, z=8)
        for k, ln in enumerate(lines):
            c.text(8, 0.22 + hgt - 0.28 - k * 0.32, ln, 13, "#f5f5f5", 1, z=9)
    # global progress bar
    g = (gstart + t) / gtotal
    ax.add_patch(Rectangle((0, 0), 16 * g, 0.06, fc=BLUE, zorder=10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)


def render_scene(args):
    idx, plan, gstart, gtotal = args
    sd = SCENES[idx]
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    out = os.path.join(BUILD, f"{sd['id']}.mp4")
    n = int(np.ceil(plan["T"] * FPS))
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-i", os.path.join(BUILD, f"{sd['id']}.wav"),
           "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2", "-shortest", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(n):
        render_frame(fig, ax, sd, plan, f / FPS, gstart, gtotal)
        fig.canvas.draw()
        proc.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].tobytes())
    proc.stdin.close()
    proc.wait()
    plt.close(fig)
    return out


def stills(plans, gtotal):
    d = os.path.join(BUILD, "stills")
    os.makedirs(d, exist_ok=True)
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    g = 0
    for sd, pl in zip(SCENES, plans):
        ends = pl["beats"][1:] + [pl["T"]]
        for i, e in enumerate(ends):
            render_frame(fig, ax, sd, pl, e - 0.5, g, gtotal)
            fig.savefig(os.path.join(d, f"{sd['id']}_{i}.png"), dpi=100, facecolor=BG)
        g += pl["T"]


def main():
    tts()
    plans = timeline()
    starts = np.cumsum([0] + [p["T"] for p in plans])
    gtotal = starts[-1]
    print(f"total length: {gtotal / 60:.1f} min")
    for p in plans:
        print(p["id"], f"{p['T']:.1f}s")
    if "--stills" in sys.argv:
        stills(plans, gtotal)
        return
    only = [a for a in sys.argv[1:] if a.startswith("s")]
    jobs = [(i, plans[i], starts[i], gtotal) for i in range(len(SCENES)) if not only or SCENES[i]["id"] in only]
    with Pool(min(len(jobs), max(1, os.cpu_count() - 1))) as pool:
        for out in pool.imap_unordered(render_scene, jobs):
            print("rendered", out)
    lst = os.path.join(BUILD, "list.txt")
    with open(lst, "w") as f:
        for s in SCENES:
            f.write(f"file '{os.path.join(BUILD, s['id'] + '.mp4')}'\n".replace("\\", "/"))
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", "-movflags", "+faststart", OUT], check=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
