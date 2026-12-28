"""Simple-words explainer video of the image module (one idea per screen).

    python make_simple_video.py tts [shard n]   # neural voice (Kokoro, runs offline); PYTHONPATH=<tools>/ttslib
    python make_simple_video.py stills          # one still per beat, for checking
    python make_simple_video.py render          # full video; PYTHONPATH=<tools>/pylib (ffmpeg)

All working files live in TOOLS (D: drive). Numbers come from results/halflife/.
"""
import os
import re
import subprocess
import sys
import wave

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np

TOOLS = os.environ.get("VIDEO_TOOLS", "D:/ml_video_tools")
WORK = f"{TOOLS}/simple"
NARR, BUILD = f"{WORK}/narration", f"{WORK}/build"
OUT = f"{TOOLS}/image_module_simple.mp4"
W, H, FPS = 1920, 1080, 24
VOICE, SPEED = "af_heart", 0.92
LEAD, SENT_GAP, SEG_GAP, TAIL = 0.7, 0.32, 0.75, 1.0

BG, CARD, INK, SOFT, LINE = "#fbfaf7", "#ffffff", "#1f2430", "#5c6270", "#dcdcd6"
BLUE, ORANGE, TEAL, GREY, RED, GREEN = "#257de0", "#e8601c", "#00967a", "#9aa0ab", "#d63a3b", "#1a8f2e"

SAY = {"CORe50": "core fifty", "SVM": "S V M", "2,020": "two thousand and twenty",
       "1,764": "one thousand seven hundred and sixty four", "3,150": "three thousand one hundred and fifty",
       "3,000": "three thousand", "6,000": "six thousand"}


def sentences(seg):
    return re.split(r"(?<=[.?!])\s+", seg)


def wav_path(sid, i, k):
    return f"{NARR}/{sid}_{i}_{k}.wav"


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, p):
    return a + (b - a) * p


class Ctx:
    """Records drawing operations, so identical consecutive frames are drawn only once."""

    def __init__(self, t, starts, R):
        self.t, self.st, self.R, self.ops = t, starts, R, []

    def on(self, beat, sent=0, off=0.0, d=0.5):
        s = self.st[beat]
        return round(ease((self.t - s[min(sent, len(s) - 1)] - off) / d), 3)

    def page(self, b0, b1=None, f=0.4):
        a = ease(self.t / f) if b0 == 0 else ease((self.t - self.st[b0][0] + 0.1) / f)
        if b1 is not None:
            a *= 1 - ease((self.t - self.st[b1][0] + 0.55) / f)
        return round(a, 3)

    def add(self, kind, a, *args):
        if a > 0.01:
            self.ops.append((kind, round(min(a, 1), 2)) + args)

    def text(self, x, y, s, size=26, c=INK, a=1.0, ha="center", bold=False, z=5):
        self.add("text", a, round(x, 3), round(y, 3), s, size, c, ha, bold, z)

    def img(self, key, x, y, s, a=1.0, ec=None, lw=5, z=3):
        self.add("img", a, key, round(x, 3), round(y, 3), s, ec, lw, z)

    def rect(self, x, y, w, h, fc=CARD, a=1.0, ec=None, lw=2, r=0.15, z=2):
        if w > 0.001 and h > 0.001:
            self.add("rect", a, round(x, 3), round(y, 3), round(w, 3), round(h, 3), fc, ec, lw, r, z)

    def line(self, xs, ys, c=SOFT, a=1.0, lw=3, ls="-", z=3):
        self.add("line", a, tuple(round(float(v), 3) for v in xs), tuple(round(float(v), 3) for v in ys), c, lw, ls, z)

    def arrow(self, x0, y0, x1, y1, c=SOFT, a=1.0, lw=4):
        self.add("arrow", a, x0, y0, x1, y1, c, lw)

    def dot(self, x, y, r, c, a=1.0, z=4):
        self.add("dot", a, round(x, 3), round(y, 3), r, c, z)

    def score(self, x, v, name, a, col, y0=2.5, full=4.6, w=1.7, extra=None, ea=0.0, start=0.0, p=1.0, size=30):
        """One big score column (0-100%)."""
        val = lerp(start, v, p)
        self.rect(x - w / 2, y0, w, full, "#eeede8", a, r=0.12)
        self.rect(x - w / 2, y0, w, full * val / 100, col, a, r=0.12, z=3)
        self.text(x, y0 + full * val / 100 + 0.32, f"{val:.1f}%", size, INK, a, bold=True)
        self.text(x, y0 - 0.42, name, 26, SOFT, a)
        if extra:
            self.text(x, y0 + full * v / 100 + 0.88, extra, 24, col, ea, bold=True)


SCENES = []


def scene(sid, title, *segs):
    def deco(fn):
        SCENES.append(dict(id=sid, title=title, segs=segs, draw=fn))
        return fn
    return deco


# ------------------------------------------------------------------------------------------ scenes
@scene("a01", "",
       "Hi! In this video, I will explain the image part of our project in very simple words. We will go slowly, one "
       "idea at a time.",
       "The whole project is about one question. Can a computer get a high score by cheating, without anyone noticing?")
def a01(c):
    c.text(8, 7.3, "The image project", 60, INK, c.page(0), bold=True)
    c.text(8, 6.3, "explained in simple words", 34, SOFT, c.page(0))
    for j, k in enumerate(["cls4", "cls8", "cls1"]):
        c.img(k, 4.0 + j * 2.8, 3.2, 2.4, c.page(0))
    c.text(8, 2.1, "Can a computer get a high score by cheating?", 38, ORANGE, c.on(1, 1), bold=True)


@scene("a02", "1.  What is cheating?",
       "Think about a student. At home, the student practises with some questions. Later, the student sits an exam.",
       "If the exam questions are new, a high mark means real learning.",
       "But what if one exam question was already in the practice sheet? The student just remembers the answer. The "
       "mark goes up, but nothing new was learned.",
       "Computers have the same problem. The practice sheet is called training data. The exam is called test data.",
       "And when exam pictures slip into the practice data, we call it leakage. It is cheating by accident.")
def a02(c):
    A1, A2 = c.on(0, 1), c.on(0, 2)
    for x, a, nm, nm2, col in ((1.6, A1, "PRACTICE", "training data", SOFT), (9.6, A2, "EXAM", "test data", BLUE)):
        c.rect(x, 2.2, 4.8, 5.0, CARD, a, ec=col, lw=4, r=0.25)
        c.text(x + 2.4, 7.65, nm, 34, col, a, bold=True)
        c.text(x + 2.4, 1.75, nm2, 28, col, c.on(3, 1 if x < 5 else 2), bold=True)
    for i in range(3):
        c.rect(2.1, 5.9 - i * 1.05, 3.8, 0.75, "#eeede8", A1, r=0.1)
        c.text(4.0, 6.27 - i * 1.05, f"question {i + 1}", 24, INK, A1)
        c.rect(10.1, 5.9 - i * 1.05, 3.8, 0.75, "#dcebfc", A2, r=0.1)
        c.text(12.0, 6.27 - i * 1.05, f"new question {'ABC'[i]}", 24, INK, A2)
    c.text(8.0, 4.7, "new\n=\nfair", 30, GREEN, c.on(1) * (1 - c.on(2)), bold=True)
    p = c.on(2, 0, 0.8, 1.6)
    if p > 0:
        x, y = lerp(10.1, 2.1, p), lerp(5.9, 2.75, p)
        c.rect(x, y, 3.8, 0.75, ORANGE, 1, r=0.1, z=6)
        c.text(x + 1.9, y + 0.37, "question A", 24, "white", 1, bold=True, z=7)
    c.text(8.0, 5.0, "seen\nbefore!", 30, ORANGE, c.on(2, 1) * (1 - c.on(4)), bold=True)
    c.text(8.0, 5.0, "LEAKAGE", 32, ORANGE, c.on(4), bold=True)


NAMES = ["plug", "phone", "scissors", "light bulb", "can", "glasses", "ball", "marker", "cup", "remote"]


@scene("a03", "2.  The pictures",
       "Now, the pictures. We used a public dataset called CORe50. It shows a hand holding everyday things.",
       "There are 10 types of things, and 5 different objects of each type. That makes 50 objects.",
       "Each object was filmed in short videos of about 15 seconds. We used 4 videos per object, each in a different "
       "place.",
       "From every video, we took one picture every half second. That gives 30 pictures per video, and 6,000 pictures "
       "in total.",
       "The computer's job is simple to say. Look at a picture, and tell which of the 10 types it is.")
def a03(c):
    A = c.page(0, 2)
    for i in range(10):
        r, k = divmod(i, 5)
        x, y = 1.5 + k * 2.7, 5.2 - r * 2.75
        a = A * c.on(0, 2, i * 0.15)
        c.img(f"cls{i}", x, y, 2.1, a)
        c.text(x + 1.05, y - 0.3, NAMES[i], 22, SOFT, a)
    c.text(8, 7.75, "10 types  ×  5 objects  =  50 objects", 32, INK, A * c.on(1), bold=True)
    B = c.page(2, 3)
    for j in range(4):
        c.img(f"sess{j}", 1.0 + j * 3.6, 3.3, 3.2, B * c.on(2, 1, j * 0.3))
    c.text(8, 7.4, "one object, 4 videos, 4 places", 34, INK, B * c.on(2, 1), bold=True)
    C = c.page(3, 4)
    for i in range(6):
        a = C * c.on(3, 0, i * 0.3)
        c.img(f"clip{i}", 1.0 + i * 2.4, 4.4, 2.1, a)
        c.text(2.05 + i * 2.4, 4.0, f"{i * 0.5:g} s", 24, SOFT, a)
    c.text(8, 7.4, "one picture every half second", 34, INK, C, bold=True)
    c.text(8, 2.6, "6,000 pictures in total", 44, BLUE, C * c.on(3, 1, 1.5), bold=True)
    D = c.page(4)
    c.img("clip0", 2.0, 3.0, 4.0, D)
    c.arrow(6.5, 5.0, 8.7, 5.0, SOFT, D * c.on(4, 1))
    c.rect(9.1, 4.1, 5.0, 1.8, CARD, D * c.on(4, 1, 0.6), ec=BLUE, lw=4, r=0.25)
    c.text(11.6, 5.0, "“It is a can”", 42, BLUE, D * c.on(4, 1, 0.6), bold=True)


@scene("a04", "3.  How the computer decides",
       "A computer cannot see like we do. So first, we turn each picture into numbers.",
       "Some numbers describe the shape. That means, where the edges are. Other numbers describe the colours.",
       "Together, each picture becomes 2,020 numbers. 1,764 are for shape, and 256 are for colour.",
       "Then our main model makes a guess. It is called a random forest. Imagine 300 small decision trees. Each tree "
       "votes, and the answer with the most support wins.",
       "We also tried a second model, called a linear SVM. We wanted to check that our story does not depend on just "
       "one model.")
def a04(c):
    A = c.page(0, 3)
    c.img("clip0", 1.2, 3.7, 3.4, A)
    c.text(2.9, 3.25, "picture", 26, SOFT, A)
    a = A * c.on(1)
    c.arrow(4.9, 5.4, 5.9, 5.4, SOFT, a)
    c.img("hog", 6.2, 3.7, 3.4, a)
    c.text(7.9, 3.25, "shape (edges)", 26, BLUE, a, bold=True)
    b = A * c.on(1, 2)
    cols = ["#1d4fa8", "#3b7be0", "#c9302c", "#d9c6b0", "#a98f7a", "#e9e4dc"]
    for i, (h, col) in enumerate(zip([1.6, 2.4, 1.0, 3.1, 2.1, 2.7], cols)):
        c.rect(11.2 + i * 0.6, 3.75, 0.48, h * b, col, b, ec=LINE, lw=1, r=0.05)
    c.text(12.9, 3.25, "colours", 26, ORANGE, b, bold=True)
    c.text(7.9, 2.35, "1,764 numbers", 28, BLUE, A * c.on(2, 1), bold=True)
    c.text(12.9, 2.35, "256 numbers", 28, ORANGE, A * c.on(2, 1, 1.6), bold=True)
    c.text(8, 7.75, "1 picture  =  2,020 numbers", 36, INK, A * c.on(2), bold=True)
    B = c.page(3, 4)
    c.text(8, 7.75, "Random forest  =  300 small trees that vote", 36, INK, B * c.on(3, 1), bold=True)
    votes = "can cup can can ball can phone can cup can".split()
    for i, v in enumerate(votes):
        x, y = 1.9 + (i % 5) * 2.0, 5.9 - (i // 5) * 2.5
        t = B * c.on(3, 2, i * 0.08)
        c.rect(x - 0.1, y - 0.75, 0.2, 0.7, "#8a6a4a", t, r=0.03)
        c.dot(x, y + 0.3, 0.55, "#5aa469", t)
        c.text(x, y - 1.05, v, 22, GREEN if v == "can" else SOFT, B * c.on(3, 3, i * 0.08), bold=v == "can")
    c.text(5.9, 1.65, "(10 of the 300 trees, as an example)", 20, SOFT, B * c.on(3, 2))
    c.rect(11.9, 3.7, 3.0, 1.9, CARD, B * c.on(3, 3, 1.5), ec=GREEN, lw=4, r=0.25)
    c.text(13.4, 4.95, "winner", 24, SOFT, B * c.on(3, 3, 1.5))
    c.text(13.4, 4.25, "can", 40, GREEN, B * c.on(3, 3, 1.5), bold=True)
    D = c.page(4)
    for x, n, s, col in ((1.8, "Random forest", "main model", BLUE), (8.8, "Linear SVM", "second model, to check", GREY)):
        c.rect(x, 3.4, 5.4, 2.8, CARD, D, ec=col, lw=4, r=0.25)
        c.text(x + 2.7, 5.2, n, 38, INK, D, bold=True)
        c.text(x + 2.7, 4.2, s, 26, SOFT, D)


def people(c, x0, n, col, a, p=1.0):
    for i in range(100):
        r, k = divmod(i, 10)
        on = i < round(n * p)
        c.dot(x0 + k * 0.42, 6.6 - r * 0.42, 0.16, col if on else "#dddcd6", a)


@scene("a05", "4.  The base score (no cheating)",
       "First, we need an honest score, with no cheating at all. We call it the base score.",
       "The computer practises on some cups. Then we test it on a cup that it has never seen before. We do the same for "
       "all 10 types.",
       "Our main model got 37.9 percent. So, out of 100 pictures, it got about 38 right.",
       "Is that bad? Let us compare it with guessing. With 10 types, a blind guess is right about 10 times out of 100.",
       "So our model is almost 4 times better than guessing, on objects it has never seen.",
       "The second model, the SVM, got 31.1 percent. That is lower, but still about 3 times better than guessing.",
       "And remember, we were not trying to get the highest score. We wanted to measure how much cheating changes the "
       "score. So 37.9 is our starting line. Please remember this number.")
def a05(c):
    A = c.page(0, 1)
    c.text(8, 5.6, "Base score", 60, BLUE, A, bold=True)
    c.text(8, 4.4, "the honest score, with no cheating", 34, SOFT, A)
    B = c.page(1, 2)
    c.text(4.4, 7.3, "practice", 32, SOFT, B, bold=True)
    for j in range(4):
        c.img(f"cup{j}", 2.1 + (j % 2) * 2.4, 4.7 - (j // 2) * 2.4, 2.2, B)
    b = B * c.on(1, 1)
    c.arrow(7.3, 4.6, 8.9, 4.6, SOFT, b)
    c.img("cup4", 9.6, 2.9, 3.6, b, ec=BLUE)
    c.text(11.4, 7.3, "exam: a new cup", 32, BLUE, b, bold=True)
    C = c.page(2, 5)
    p = c.on(2, 0, 0.8, 1.6)
    people(c, 2.1, 38, BLUE, C, p)
    c.text(4.0, 7.5, "our model", 30, BLUE, C, bold=True)
    c.text(4.0, 2.05, "37.9%", 46, BLUE, C * p, bold=True)
    g = C * c.on(3, 1)
    people(c, 9.9, 10, GREY, g)
    c.text(11.8, 7.5, "blind guessing", 30, SOFT, g, bold=True)
    c.text(11.8, 2.05, "10%", 46, SOFT, C * c.on(3, 2), bold=True)
    c.text(7.9, 4.7, "almost\n4 times\nbetter", 30, GREEN, C * c.on(4), bold=True)
    D = c.page(5, 6)
    for x, v, n, col in ((4.0, 10.0, "guessing", GREY), (8.0, 31.1, "second model (SVM)", TEAL),
                         (12.0, 37.9, "main model (forest)", BLUE)):
        c.score(x, v, n, D, col, p=c.on(5, 0, 0.2, 1.0))
    F = c.page(6)
    c.text(8, 6.9, "our starting line", 34, SOFT, F * c.on(6, 2))
    c.text(8, 5.0, "37.9%", 110, BLUE, F * c.on(6, 2), bold=True)
    c.text(8, 3.0, "Does cheating push this number up?", 34, ORANGE, F * c.on(6, 1), bold=True)


@scene("a06", "5.  Two ways to cheat",
       "Now we cheat on purpose, to see what happens. There are 2 ways to do it.",
       "The first way is a copy. We take an exam picture, change it a little, and put it in the practice data.",
       "An easy copy has a small change. For example, it is a bit brighter, or lower in quality.",
       "A hard copy has a bigger change. For example, it is flipped, cropped or blurred.",
       "The second way is a neighbour. This is not a copy. It is another picture from the same video, taken a moment "
       "later.",
       "Look closely. The can has moved a little. But the wall, the hand and the light are the same.")
def a06(c):
    A = c.page(0, 1)
    c.rect(1.8, 3.6, 5.6, 2.6, CARD, A * c.on(0, 1), ec=TEAL, lw=5, r=0.25)
    c.text(4.6, 4.9, "1.  Copy", 46, TEAL, A * c.on(0, 1), bold=True)
    c.rect(8.6, 3.6, 5.6, 2.6, CARD, A * c.on(0, 1, 0.5), ec=ORANGE, lw=5, r=0.25)
    c.text(11.4, 4.9, "2.  Neighbour", 46, ORANGE, A * c.on(0, 1, 0.5), bold=True)
    B = c.page(1, 4)
    c.img("clip0", 1.0, 3.1, 3.6, B, ec=BLUE)
    c.text(2.8, 7.1, "exam picture", 28, BLUE, B, bold=True)
    c.text(10.2, 7.75, "COPY  =  same picture, small change", 32, TEAL, B * c.on(1, 1), bold=True)
    e, h = B * c.on(1, 1, 1.5), B * c.on(3)
    c.img("easy1", 6.1, 4.55, 2.4, e, ec=TEAL)
    c.img("easy0", 9.0, 4.55, 2.4, e, ec=TEAL)
    c.text(13.4, 6.0, "easy copy", 32, TEAL, B * c.on(2), bold=True)
    c.text(13.4, 5.35, "brighter / low quality", 24, SOFT, B * c.on(2))
    c.img("hard1", 6.1, 1.65, 2.4, h, ec=TEAL)
    c.img("hard0", 9.0, 1.65, 2.4, h, ec=TEAL)
    c.text(13.4, 3.1, "hard copy", 32, TEAL, h, bold=True)
    c.text(13.4, 2.45, "flipped / cropped", 24, SOFT, h)
    D = c.page(4)
    c.img("clip0", 2.3, 2.5, 4.4, D, ec=BLUE)
    c.text(4.5, 7.4, "exam picture", 30, BLUE, D, bold=True)
    c.img("clip1", 9.3, 2.5, 4.4, D * c.on(4, 2), ec=ORANGE)
    c.text(11.5, 7.4, "neighbour: half a second later", 30, ORANGE, D * c.on(4, 2), bold=True)
    c.text(8, 1.75, "same wall, same hand, same light", 30, INK, D * c.on(5, 2), bold=True)


@scene("a07", "6.  Making it a fair test",
       "We wanted a fair test. So every time, the computer practised with the same number of pictures. It was 3,150.",
       "3,000 of them always stayed the same. We only changed the last 150.",
       "Those 150 were either normal pictures, or copies, or neighbours.",
       "So if the score goes up, we know why. It is because of those 150 pictures.",
       "We repeated this 10 times with different random choices, and took the average.")
def a07(c):
    A = c.page(0)
    c.text(8, 7.3, "3,150 practice pictures", 40, INK, A * c.on(0, 2), bold=True)
    c.rect(1.5, 5.0, 11.4, 1.4, GREY, A * c.on(1), r=0.12)
    c.text(7.2, 5.7, "3,000 always the same", 32, "white", A * c.on(1), bold=True)
    b = A * c.on(1, 1)
    c.rect(13.05, 5.0, 1.4, 1.4, ORANGE, b, r=0.12)
    c.text(13.75, 5.7, "150", 30, "white", b, bold=True)
    c.text(13.75, 4.6, "changes", 24, ORANGE, b, bold=True)
    for j, (s, col) in enumerate((("normal pictures", BLUE), ("copies", TEAL), ("neighbours", ORANGE))):
        a = A * c.on(2, 0, 0.6 + j * 0.8)
        c.rect(1.5 + j * 4.5, 2.9, 4.0, 1.1, CARD, a, ec=col, lw=4, r=0.2)
        c.text(3.5 + j * 4.5, 3.45, s, 28, col, a, bold=True)
    c.text(8, 1.9, "10 repeats, then the average", 30, SOFT, A * c.on(4))


@scene("a08", "7.  Result: copies",
       "Result one: copies. Our honest score was 37.9 percent.",
       "With easy copies in the practice data, the score jumped to 97.7 percent. That is about 60 points higher.",
       "With hard copies, it was 74.7 percent. That is about 37 points higher.",
       "Did the computer become smarter? No. It just remembered the answers.")
def a08(c):
    A = c.page(0)
    c.score(3.6, 37.9, "honest", A, BLUE, p=c.on(0, 1, 0, 1.0))
    c.score(8.0, 97.7, "easy copies", A * c.on(1), TEAL, start=37.9, p=c.on(1, 0, 1.0, 1.4), extra="+59.9 points",
            ea=A * c.on(1, 1))
    c.score(12.4, 74.7, "hard copies", A * c.on(2), TEAL, start=37.9, p=c.on(2, 0, 0.4, 1.4), extra="+36.9 points",
            ea=A * c.on(2, 1))
    c.line([1.8, 14.2], [2.5 + 4.6 * 0.379] * 2, BLUE, A * c.on(1), 2.5, "--", 6)
    c.text(14.3, 7.7, "not smarter,\njust remembering", 26, ORANGE, c.on(3, 1), bold=True)


NEI = [(3.0, "½ second", 56.9, "+19.1", (1, 0)), (5.4, "1 second", 54.0, "+16.1", (2, 0)),
       (7.8, "2½ seconds", 48.9, "+11.0", (3, 0)), (10.2, "5 seconds", 49.7, "+11.8", (4, 0)),
       (12.6, "10 seconds", 48.8, "+10.9", (4, 1))]


@scene("a09", "8.  Result: neighbours",
       "Result two: neighbours. This is the most interesting part, because there are no copies here.",
       "First, the practice pictures started half a second away from the exam pictures. The score went up to 56.9 "
       "percent. That is 19.1 extra points.",
       "At 1 second away, it was 54.0. That is 16.1 extra points.",
       "At two and a half seconds away, it was 48.9. That is 11 extra points.",
       "At 5 seconds, it was 49.7, so 11.8 extra. At 10 seconds, it was 48.8, so 10.9 extra. The extra points stopped "
       "falling.",
       "Then we tried the same object, filmed in a different place. The score was only 40.0. That is just 2.1 extra "
       "points, so the help almost disappeared.")
def a09(c):
    A = c.page(0, 1)
    c.img("clip0", 3.0, 3.0, 4.0, A, ec=BLUE)
    c.text(5.0, 7.4, "exam", 30, BLUE, A, bold=True)
    c.img("clip1", 9.0, 3.0, 4.0, A, ec=ORANGE)
    c.text(11.0, 7.4, "practice", 30, ORANGE, A, bold=True)
    B = c.page(1, 5)
    for x, n, v, e, (bt, sn) in NEI:
        c.score(x, v, n, B * c.on(bt, sn), ORANGE, start=37.9, p=c.on(bt, sn, 0.5, 1.0), extra=e,
                ea=B * c.on(bt, sn, 2.2 if bt != 1 else 5.0), w=1.6, size=26)
    c.line([1.8, 13.8], [2.5 + 4.6 * 0.379] * 2, BLUE, B, 3, "--", 6)
    c.text(14.75, 2.5 + 4.6 * 0.379, "honest\n37.9%", 22, BLUE, B, bold=True)
    c.text(8, 1.5, "how far the practice pictures are from the exam pictures", 24, SOFT, B)
    C = c.page(5)
    c.img("clip0", 0.9, 4.6, 2.7, C, ec=BLUE)
    c.img("sess1", 0.9, 1.6, 2.7, C * c.on(5), ec=ORANGE)
    c.text(5.0, 5.9, "exam", 28, BLUE, C, bold=True)
    c.text(5.2, 2.95, "same can,\nother place", 26, ORANGE, C * c.on(5), bold=True)
    c.score(9.0, 37.9, "honest", C, BLUE)
    c.score(12.6, 40.0, "other place", C * c.on(5, 1), ORANGE, start=37.9, p=c.on(5, 1), extra="+2.1 points",
            ea=C * c.on(5, 2))


@scene("a10", "9.  Why it fades like hot tea",
       "Here is an easy way to remember this. Think of a cup of hot tea. It cools quickly at first. Then it stays at "
       "room temperature.",
       "The extra points do the same thing. They fall quickly at first. The part that fades is cut in half about every "
       "0.6 seconds. The exact value is 0.59, and we call it the half-life.",
       "But the extra points do not fall to zero. Even 10 seconds away, about 11 points are left. We call this the "
       "floor.",
       "Why does this happen? Our best guess is the background. In the same video, the wall and the light stay the "
       "same, so they give the computer a hint. We did not test this directly, so it is still a guess.")
def a10(c):
    A = c.page(0, 3)
    x0, y0, L, S = 2.4, 2.4, 11.6, 0.2
    X, Y = (lambda t: x0 + L * t / 10.5), (lambda v: y0 + S * v)
    c.line([x0, x0 + L], [y0, y0], INK, A, 3)
    c.line([x0, x0], [y0, y0 + 5.3], INK, A, 3)
    tea = 1 - c.on(1)
    c.text(x0 + L / 2, 1.75, "time", 26, SOFT, A * tea)
    c.text(x0 + 0.2, 7.75, "heat of the tea", 26, SOFT, A * tea, ha="left")
    c.text(x0 + L / 2, 1.75, "seconds between practice and exam pictures", 26, SOFT, A * c.on(1))
    c.text(x0 + 0.2, 7.75, "extra points", 26, ORANGE, A * c.on(1), ha="left", bold=True)
    p = c.on(0, 2, 0, 5.0)
    if p > 0:
        ts = np.linspace(0, 10.3 * p, 80)
        c.line([X(t) for t in ts], [Y(11.1 + 14.8 * 2 ** (-t / 0.59)) for t in ts], RED, A * tea, 6)
    q = c.on(1, 0, 0.3, 3.0)
    if q > 0:
        ts = np.linspace(0.5, 0.5 + 9.7 * q, 80)
        c.line([X(t) for t in ts], [Y(11.1 + 14.8 * 2 ** (-t / 0.59)) for t in ts], ORANGE, A * c.on(1), 6)
        for t, v in ((0.5, 19.1), (1, 16.1), (2.5, 11.0), (5, 11.8), (10, 10.9)):
            c.dot(X(t), Y(v), 0.15, INK, A * c.on(1, 0, 0.5 + t * 0.25), z=7)
            if t != 1:
                c.text(X(t), y0 - 0.28, "½" if t == 0.5 else ("2½" if t == 2.5 else f"{t}"), 22, SOFT, A * c.on(1))
            else:
                c.text(X(t), y0 - 0.28, "1", 22, SOFT, A * c.on(1))
    c.rect(6.6, 6.1, 7.4, 1.2, CARD, A * c.on(1, 3), ec=ORANGE, lw=4, r=0.2)
    c.text(10.3, 6.7, "half-life = 0.59 seconds", 32, ORANGE, A * c.on(1, 3), bold=True)
    c.line([x0, x0 + L], [Y(11.1)] * 2, BLUE, A * c.on(2, 1), 3, "--")
    c.text(10.3, Y(11.1) - 0.55, "floor = about 11 points", 32, BLUE, A * c.on(2, 2), bold=True)
    B = c.page(3)
    for j, k in enumerate(["clip0", "clip10", "clip20"]):
        c.img(k, 1.3 + j * 4.7, 3.0, 4.0, B)
        c.text(3.3 + j * 4.7, 2.55, ["start", "5 seconds later", "10 seconds later"][j], 26, SOFT, B)
    c.text(8, 7.65, "the can moves, but the wall stays the same", 34, INK, B * c.on(3, 2), bold=True)
    c.text(8, 1.7, "(our best guess, not tested)", 28, ORANGE, B * c.on(3, 3), bold=True)


@scene("a11", "10.  Can we catch the cheating?",
       "Can we catch the cheating? People often use a checker. It compares the practice pictures with the exam pictures, "
       "and removes the ones that look the same.",
       "A popular checker gives every picture a fingerprint. The fingerprint is 64 small squares, black or white. If 8 "
       "squares or fewer are different, it says: this is a copy.",
       "For an easy copy, less than 1 square is different, on average. So it is easy to catch.",
       "For a neighbour, half a second away, about 24 squares are different.",
       "For a totally different object, it is about 31. So to the checker, a neighbour looks almost like a different "
       "object.",
       "And the results show it. Counting easy and hard copies together, the "
       "checker found about 68 out of 100. But it found only about 3 out of 100 "
       "neighbours.")
def a11(c):
    A = c.page(0, 1)
    for x, k, s, col in ((1.6, "clip0", "exam", BLUE), (10.8, "easy1", "practice", TEAL)):
        c.img(k, x, 3.0, 3.6, A, ec=col)
        c.text(x + 1.8, 7.05, s, 30, col, A, bold=True)
    c.rect(6.1, 3.9, 3.8, 1.8, CARD, A * c.on(0, 1), ec=INK, lw=4, r=0.25)
    c.text(8, 4.8, "CHECKER\nsame?", 32, INK, A * c.on(0, 1), bold=True)
    B = c.page(1, 5)
    items = [("exam picture", "clip0", "fp0", BLUE, "", (1, 0)), ("easy copy", "easy0", "fp1", TEAL, "0.8", (2, 0)),
             ("neighbour", "clip1", "fp2", ORANGE, "23.8", (3, 0)), ("different object", "other", "fp3", SOFT, "31.2", (4, 0))]
    for j, (n, k, f, col, v, (bt, sn)) in enumerate(items):
        x = 0.9 + j * 3.75
        a = B * c.on(bt, sn)
        c.text(x + 1.45, 7.75, n, 28, col, a, bold=True)
        c.img(k, x + 0.4, 5.3, 2.1, a)
        c.img(f, x + 0.4, 2.9, 2.1, a * (c.on(1, 1) if j == 0 else 1), ec=LINE, lw=2)
        if v:
            c.text(x + 1.45, 2.35, v, 40, col, a, bold=True)
            c.text(x + 1.45, 1.75, "squares different", 24, SOFT, a)
        else:
            c.text(x + 1.45, 2.2, "fingerprint", 24, SOFT, a * c.on(1, 0, 1.5))
    c.text(10.5, 8.42, "8 or fewer different  =  “copy”", 26, INK, B * c.on(1, 2), bold=True)
    C = c.page(5)
    a, b = C * c.on(5, 1), C * c.on(5, 2)
    people(c, 2.1, 68, TEAL, a)
    c.text(4.0, 7.5, "copies found", 30, TEAL, a, bold=True)
    c.text(4.0, 2.05, "68.3%", 46, TEAL, a, bold=True)
    people(c, 9.9, 3, ORANGE, b)
    c.text(11.8, 7.5, "neighbours found", 30, ORANGE, b, bold=True)
    c.text(11.8, 2.05, "3.3%", 46, ORANGE, b, bold=True)


def before_after(c, b, v0, v1, name, a, col, p, x=8.0, S=0.07, y0=2.5, good=True):
    c.text(x, 7.7, name, 34, col, a, bold=True)
    for dx, v, s, aa in ((-1.7, v0, "before", a), (1.7, v1, "after", a * p)):
        h = max(S * v * (1 if dx < 0 else p), 0.03)
        c.rect(x + dx - 1.0, y0, 2.0, h, col if dx < 0 else GREEN if good else RED, aa, r=0.1)
        c.text(x + dx, y0 + h + 0.35, f"+{v:.1f}", 36, INK, aa, bold=True)
        c.text(x + dx, y0 - 0.4, s, 26, SOFT, aa)


@scene("a12", "11.  Cleaning the practice data",
       "Next, we let the checker clean the practice data. Then we trained the computer again.",
       "For easy copies, it worked almost perfectly. The extra points went from 59.9 down to 0.3. So 99.6 percent of "
       "the cheating was removed.",
       "For neighbours, half a second away, it did not help at all. It was 19.1 extra points before, and 19.6 after.",
       "Then we trained a smarter checker, to look for neighbours. It cut the neighbour points from 19.1 to 7.9. That "
       "is better.",
       "But it got worse at easy copies. It left 19.4 extra points there.",
       "So, no checker that we tested could catch both kinds.")
def a12(c):
    A = c.page(0, 1)
    for j, (s, col) in enumerate((("1. check", INK), ("2. remove", RED), ("3. train again", BLUE))):
        a = A * c.on(0, 0 if j < 2 else 1, j * 0.6 if j < 2 else 0)
        c.rect(1.3 + j * 4.7, 3.9, 4.0, 1.8, CARD, a, ec=col, lw=4, r=0.25)
        c.text(3.3 + j * 4.7, 4.8, s, 34, col, a, bold=True)
    B = c.page(1, 2)
    before_after(c, 1, 59.9, 0.3, "easy copies: extra points", B, TEAL, c.on(1, 1, 1.2, 1.0))
    c.text(13.3, 4.8, "99.6%\nremoved", 40, GREEN, B * c.on(1, 2), bold=True)
    C = c.page(2, 3)
    before_after(c, 2, 19.1, 19.6, "neighbours: extra points", C, ORANGE, c.on(2, 1, 1.5, 1.0), S=0.2, good=False)
    c.text(13.3, 4.8, "nothing\nremoved", 40, RED, C * c.on(2, 1, 2.8), bold=True)
    D = c.page(3, 5)
    c.text(8, 8.45, "the smarter checker", 30, INK, D, bold=True)
    before_after(c, 3, 19.1, 7.9, "neighbours", D, ORANGE, c.on(3, 1, 0.8, 1.0), x=4.4)
    before_after(c, 4, 59.9, 19.4, "easy copies", D * c.on(4), TEAL, c.on(4, 1), x=11.6, good=False)
    F = c.page(5)
    c.text(5.9, 7.5, "copies", 34, TEAL, F, bold=True)
    c.text(11.4, 7.5, "neighbours", 34, ORANGE, F, bold=True)
    rows = [("normal checker", ("catches most", GREEN), ("misses", RED)),
            ("smarter checker", ("leaves some", RED), ("catches more", GREEN))]
    for i, (n, l, r) in enumerate(rows):
        y = 5.0 - i * 2.2
        c.text(1.0, y + 0.8, n, 28, INK, F, ha="left", bold=True)
        for x, (s, col) in ((5.9, l), (11.4, r)):
            c.rect(x - 1.0 + (0 if x < 8 else -1.0) - (0.6 if x < 8 else 0), y - 0.0, 4.2 if x > 8 else 3.4, 1.5, CARD, F,
                   ec=col, lw=4, r=0.2)
            c.text(x + 0.1, y + 0.75, s, 27, col, F, bold=True)


@scene("a13", "12.  What to remember",
       "Let us put it all together. There are 3 things to remember.",
       "One. Our honest score was 37.9 percent. That is almost 4 times better than guessing.",
       "Two. Pictures from the same video push the score up, even when they are not copies. Half a second away gave 19.1 "
       "extra points.",
       "Three. The normal checker catches easy copies, but it misses neighbours.",
       "So, what should people do? Never split one video between practice and exam. Keep the whole video on one side.",
       "Our work has limits too. We used one dataset and simple models, so other data may give different numbers.",
       "That is the whole project. Thank you for watching!")
def a13(c):
    A = c.page(0, 4)
    c.text(8, 5.0, "3 things to remember", 54, INK, c.page(0, 1), bold=True)
    for j, (big, s, col) in enumerate((("37.9%", "honest score", BLUE), ("+19.1", "extra points from\nneighbours", ORANGE),
                                       ("3 in 100", "neighbours found by\nthe normal checker", RED))):
        a = A * c.on(j + 1)
        c.rect(0.9 + j * 4.9, 2.6, 4.4, 4.4, CARD, a, ec=col, lw=5, r=0.3)
        c.text(3.1 + j * 4.9, 5.5, big, 48, col, a, bold=True)
        c.text(3.1 + j * 4.9, 3.8, s, 26, INK, a)
    B = c.page(4, 5)
    c.text(8, 7.4, "Keep the whole video on one side", 40, GREEN, B * c.on(4, 2), bold=True)
    for r, (s, k, col) in enumerate((("practice", "clip", SOFT), ("exam", "sess", BLUE))):
        y = 4.5 - r * 2.6
        a = B * c.on(4, 1, r * 0.4)
        c.text(2.0, y + 1.0, s, 32, col, a, bold=True)
        for i in range(5):
            c.img(f"clip{i * 3}" if r == 0 else f"cupv{i}", 3.8 + i * 2.3, y, 2.1, a, ec=col)
    C = c.page(5, 6)
    c.text(8, 6.4, "Limits", 44, INK, C, bold=True)
    c.text(8, 4.9, "one dataset", 36, SOFT, C * c.on(5, 1), bold=True)
    c.text(8, 3.9, "simple models", 36, SOFT, C * c.on(5, 1, 1.2), bold=True)
    D = c.page(6)
    c.text(8, 5.4, "Thank you!", 64, BLUE, D, bold=True)
    c.text(8, 4.0, "copies are not the only way to cheat", 32, SOFT, D)


# ------------------------------------------------------------------------------------------ pipeline
def jobs():
    return [(s["id"], i, k, x) for s in SCENES for i, seg in enumerate(s["segs"]) for k, x in enumerate(sentences(seg))]


def speech(x):
    for a, b in SAY.items():
        x = x.replace(a, b)
    return x


def tts(shard, n):
    import onnxruntime as ort
    from kokoro_onnx import Kokoro
    os.makedirs(NARR, exist_ok=True)
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 4
    k = Kokoro.from_session(ort.InferenceSession(f"{TOOLS}/model/kokoro-v1.0.onnx", opt,
                                                 providers=["CPUExecutionProvider"]), f"{TOOLS}/model/voices-v1.0.bin")
    for j, (sid, i, q, x) in enumerate(jobs()):
        if j % n != shard:
            continue
        p, tag = wav_path(sid, i, q), f"v2|{VOICE}|{SPEED}|{speech(x)}"
        if os.path.exists(p) and os.path.exists(p + ".txt") and open(p + ".txt", encoding="utf-8").read() == tag:
            continue
        a, sr = k.create(speech(x), voice=VOICE, speed=SPEED, lang="en-us")
        a = a * min(1.0, 0.9 / np.abs(a).max())            # keep headroom: no clipping
        with wave.open(p, "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
            w.writeframes((a * 32767).astype(np.int16).tobytes())
        open(p + ".txt", "w", encoding="utf-8").write(tag)


def timeline():
    os.makedirs(BUILD, exist_ok=True)
    plans = []
    for s in SCENES:
        t, starts, subs, chunks = LEAD, [], [], []
        for i, seg in enumerate(s["segs"]):
            row = []
            for k, x in enumerate(sentences(seg)):
                with wave.open(wav_path(s["id"], i, k)) as w:
                    sr, a = w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), np.int16)
                row.append(t)
                chunks.append((t, a))
                subs.append((t - 0.05, t + len(a) / sr + 0.25, x))
                t += len(a) / sr + SENT_GAP
            starts.append(row)
            t += SEG_GAP - SENT_GAP
        T = np.ceil((t - SEG_GAP + TAIL) * FPS) / FPS
        buf = np.zeros(int(T * sr) + 1, np.int16)
        for st, a in chunks:
            o = int(st * sr)
            buf[o:o + len(a)] = a[:len(buf) - o]
        with wave.open(f"{BUILD}/{s['id']}.wav", "wb") as w:
            w.setnchannels(1), w.setsampwidth(2), w.setframerate(sr)
            w.writeframes(buf.tobytes())
        plans.append(dict(T=float(T), starts=starts, subs=subs))
    return plans


def resources():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import make_video as mv
    R0 = mv.load_resources()
    R = {f"cls{i}": im for i, im in enumerate(R0["classes"])}
    R.update({f"clip{i}": im for i, im in enumerate(R0["clip"])})
    R.update({f"sess{i}": im for i, im in enumerate(R0["sessions"])})
    R.update({f"easy{i}": im for i, im in enumerate(R0["easy"])})
    R.update({f"hard{i}": im for i, im in enumerate(R0["hard"])})
    R.update({f"cup{i}": im for i, im in enumerate(R0["cups_train"] + [R0["cup_test"]])})
    v = mv.frames(4, 43)
    R.update({f"cupv{i}": v[i * 3] for i in range(5)})
    R["other"] = R0["other_obj"]
    hv = R0["hogvis"] ** 0.6
    R["hog"] = (255 - hv[..., None] * (255 - np.array([20, 70, 160]))).astype(np.uint8)
    base = R0["ph_test"]
    for j, bits in enumerate([base] + R0["ph_cmp"]):          # real 64-bit hashes; differing squares in orange-red
        im = np.full((8 * 20, 8 * 20, 3), 215, np.uint8)
        for r in range(8):
            for k in range(8):
                col = (214, 58, 59) if bits[r, k] != base[r, k] else ((35, 38, 48) if bits[r, k] else (255, 255, 255))
                im[r * 20 + 1:r * 20 + 19, k * 20 + 1:k * 20 + 19] = col
        R[f"fp{j}"] = im
    return R


def draw_ops(ax, ops, R):
    from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
    ax.cla()
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), 16, 9, fc=BG, zorder=0))
    for op in ops:
        kind, a = op[:2]
        if kind == "text":
            x, y, s, size, c, ha, bold, z = op[2:]
            ax.text(x, y, s, fontsize=size * 0.72, color=c, alpha=a, ha=ha, va="center", zorder=z, linespacing=1.25,
                    fontweight="bold" if bold else "normal")
        elif kind == "img":
            key, x, y, s, ec, lw, z = op[2:]
            ax.imshow(R[key], extent=(x, x + s, y, y + s), alpha=a, zorder=z, aspect="auto",
                      interpolation="nearest" if key.startswith("fp") else "bicubic")
            if ec:
                ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=ec, lw=lw, alpha=a, zorder=z + 0.5))
        elif kind == "rect":
            x, y, w, h, fc, ec, lw, r, z = op[2:]
            r = min(r, w / 2, h / 2)
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc,
                                        ec=ec or "none", lw=lw if ec else 0, alpha=a, zorder=z))
        elif kind == "line":
            xs, ys, c, lw, ls, z = op[2:]
            ax.plot(xs, ys, color=c, alpha=a, lw=lw, ls=ls, zorder=z)
        elif kind == "arrow":
            x0, y0, x1, y1, c, lw = op[2:]
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, alpha=a,
                                                                mutation_scale=30), zorder=4)
        else:
            x, y, r, c, z = op[2:]
            ax.add_patch(Circle((x, y), r, fc=c, ec="none", alpha=a, zorder=z))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)


def frame_ops(sd, plan, t):
    c = Ctx(t, plan["starts"], None)
    if sd["title"]:
        c.text(0.6, 8.45, sd["title"], 28, SOFT, ease(t / 0.4), ha="left", bold=True)
    sd["draw"](c)
    for a, b, x in plan["subs"]:
        if a <= t < b:
            words, lines = x.split(), [""]
            for w in words:
                if len(lines[-1]) + len(w) > 84:
                    lines.append("")
                lines[-1] = (lines[-1] + " " + w).strip()
            c.text(8, 0.72, "\n".join(lines), 28, INK, 1.0, z=9)
    return c.ops


def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig = plt.figure(figsize=(W / 120, H / 120), dpi=120)
    return fig, fig.add_axes([0, 0, 1, 1])


def render_scene(job):
    idx, plan, g0, gt = job
    import imageio_ffmpeg
    sd, R = SCENES[idx], resources()
    fig, ax = figure()
    out = f"{BUILD}/{sd['id']}.mp4"
    n = int(round(plan["T"] * FPS))
    pr = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt",
                           "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", f"{BUILD}/{sd['id']}.wav",
                           "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-threads", "2", "-pix_fmt", "yuv420p",
                           "-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-t", f"{plan['T']:.4f}", out],
                          stdin=subprocess.PIPE)
    last, buf, drawn = None, None, 0
    blue = np.array([37, 125, 224], np.uint8)
    for f in range(n):
        ops = frame_ops(sd, plan, f / FPS)
        if ops != last:
            draw_ops(ax, ops, R)
            fig.canvas.draw()
            buf, last, drawn = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy(), ops, drawn + 1
        buf[-8:, :int(W * (g0 + f / FPS) / gt)] = blue
        pr.stdin.write(buf.tobytes())
    pr.stdin.close()
    if pr.wait():
        raise RuntimeError(f"ffmpeg failed for {sd['id']}")
    return f"{sd['id']}: {n} frames, {drawn} drawn"


def still_scene(job):
    idx, plan = job
    sd, R = SCENES[idx], resources()
    fig, ax = figure()
    os.makedirs(f"{WORK}/stills", exist_ok=True)
    ends = [r[0] - 0.6 for r in plan["starts"][1:]] + [plan["T"] - 0.05]
    for i, t in enumerate(ends):
        draw_ops(ax, frame_ops(sd, plan, t), R)
        fig.savefig(f"{WORK}/stills/{sd['id']}_{i}.png", dpi=60)


def main():
    mode = sys.argv[1]
    if mode == "tts":
        return tts(int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 2 else tts(0, 1)
    from multiprocessing import Pool
    plans = timeline()
    g = np.cumsum([0] + [p["T"] for p in plans])
    print(f"length {g[-1] / 60:.2f} min")
    with Pool(8) as pool:
        if mode == "stills":
            pool.map(still_scene, list(enumerate(plans)), chunksize=1)
            return
        for r in pool.imap_unordered(render_scene, [(i, p, g[i], g[-1]) for i, p in enumerate(plans)], chunksize=1):
            print(r, flush=True)
    import imageio_ffmpeg
    with open(f"{BUILD}/list.txt", "w") as f:
        f.writelines(f"file '{BUILD}/{s['id']}.mp4'\n" for s in SCENES)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i",
                    f"{BUILD}/list.txt", "-c", "copy", "-movflags", "+faststart", OUT], check=True)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
