"""Short clip: what 'never seen' means, and whether every image classifier leaks. Same usage as make_simple_video.py."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_simple_video as m
from make_simple_video import BLUE, CARD, GREEN, GREY, INK, LINE, ORANGE, RED, SOFT, lerp, scene

m.SCENES.clear()
m.WORK = f"{m.TOOLS}/unseen"
m.NARR, m.BUILD, m.OUT = f"{m.WORK}/narration", f"{m.WORK}/build", f"{m.TOOLS}/never_seen_explained.mp4"
_base = m.resources


def resources():
    R = _base()
    import make_video as mv
    R.update({f"red{i}": im for i, im in enumerate(mv.frames(1, 41)[:8])})
    return R


m.resources = resources


@scene("b01", "1.  What does “never seen” mean?",
       "What does it mean, when we say the computer has never seen an object? Let us use cups.",
       "Our dataset has 5 different cups. The computer practises with 4 of them. We hide the fifth cup.",
       "In the exam, we show only the hidden cup. The computer has never seen this cup, in any picture.",
       "So it cannot remember the answer. It must use what it learned from the other 4 cups. That is hard, but it is "
       "fair.")
def b01(c):
    c.text(4.6, 7.6, "PRACTICE", 34, SOFT, c.on(1, 1), bold=True)
    c.text(12.6, 7.6, "EXAM", 34, BLUE, c.on(2), bold=True)
    c.rect(1.2, 1.8, 6.8, 5.4, CARD, c.on(1, 1), ec=SOFT, lw=4, r=0.25)
    c.rect(10.0, 1.8, 5.2, 5.4, CARD, c.on(2), ec=BLUE, lw=4, r=0.25)
    p, q = c.on(1, 1, 0, 1.0), c.on(2, 0, 0.3, 1.0)
    for j in range(4):
        x, y = lerp(0.8 + j * 2.95, 1.9 + (j % 2) * 2.85, p), lerp(3.6, 4.6 - (j // 2) * 2.55, p)
        c.img(f"cup{j}", x, y, 2.4, c.on(0, 1, j * 0.2))
    c.img("cup4", lerp(12.6, 10.9, q), lerp(3.6, 2.8, q), 2.4 if q < 0.5 else 3.4,
          c.on(0, 1, 0.8) * (1 - 0.85 * c.on(1, 2) * (1 - c.on(2))), ec=BLUE if q > 0.5 else None, z=6)
    c.text(13.8, 4.8, "hidden", 34, RED, c.on(1, 2) * (1 - c.on(2)), bold=True, z=8)
    c.text(12.6, 2.25, "a cup it never saw", 28, BLUE, c.on(2, 1), bold=True)


@scene("b02", "2.  What does “already seen” look like?",
       "Now look at a random mix. Here is one video of one cup, cut into pictures.",
       "We put these pictures into practice and exam at random.",
       "Now look at this exam picture. The practice data has almost the same picture, taken half a second earlier.",
       "It is a new picture, but it is not a new cup. So the computer can simply remember it.")
def b02(c):
    exam = (3, 6)
    p = c.on(1, 0, 0.6, 1.2)
    for i in range(8):
        y = lerp(4.0, 1.9 if i in exam else 5.4, p)
        dim = 1 - 0.75 * c.on(2) * (i not in (2, 3))
        hot = c.on(2) > 0.5 and i in (2, 3)
        c.img(f"red{i}", 1.9 + i * 1.7, y, 1.6, c.on(0, 1, i * 0.12) * dim, ec=ORANGE if hot else None)
    c.text(0.95, 6.2, "practice", 26, SOFT, p, bold=True)
    c.text(0.95, 2.7, "exam", 26, BLUE, p, bold=True)
    c.line([1.9, 15.4], [4.45, 4.45], LINE, p, 3)
    c.rect(4.6, 4.1, 5.2, 0.7, m.BG, c.on(2, 1), r=0.05, z=7)
    c.text(7.2, 4.45, "almost the same picture", 32, ORANGE, c.on(2, 1), bold=True, z=8)
    c.text(12.2, 7.6, "new picture, old cup", 34, RED, c.on(3), bold=True)


@scene("b03", "3.  Same model, two exams",
       "We gave the same model both kinds of exam. With the random mix, it got 82.6 percent.",
       "With objects it had never seen, it got 41.5 percent.",
       "The model is the same. Only the exam changed. The first score looks better, but the model had already seen those "
       "objects.")
def b03(c):
    A = c.page(0)
    c.score(5.0, 82.6, "random mix", A * c.on(0, 1), ORANGE, p=c.on(0, 1, 0.3, 1.2), size=36)
    c.score(11.0, 41.5, "never-seen objects", A * c.on(1), BLUE, p=c.on(1, 0, 0.3, 1.2), size=36)
    c.text(5.0, 1.45, "already seen", 28, ORANGE, c.on(2, 2), bold=True)
    c.text(11.0, 1.45, "fair test", 28, GREEN, c.on(2, 2), bold=True)


@scene("b04", "4.  Do all image classifiers leak?",
       "So, do all image classifiers have this problem? No.",
       "If every picture shows a different thing, like photos of different cats, a random mix is usually fine.",
       "But if many pictures come from the same video, or the same object, a random mix can leak.",
       "So always ask one question. Could the same object be in both practice and exam?")
def b04(c):
    A = c.page(0, 3)
    c.text(8, 4.6, "No, not all", 60, GREEN, c.on(0, 1) * c.page(0, 1), bold=True)
    for i in range(4):
        a = A * c.on(1, 0, i * 0.25)
        c.rect(1.0 + i * 2.2, 5.0, 2.0, 1.6, CARD, a, ec=GREY, lw=3)
        c.text(2.0 + i * 2.2, 5.8, f"cat {i + 1}", 28, INK, a, bold=True)
        c.img(f"red{i}", 1.2 + i * 2.2, 2.1, 1.7, A * c.on(2, 0, i * 0.25))
    c.text(12.6, 5.8, "different things:\nusually fine", 32, GREEN, A * c.on(1, 0, 2.5), bold=True)
    c.text(12.6, 2.95, "same video:\ncan leak", 32, RED, A * c.on(2, 0, 2.5), bold=True)
    B = c.page(3)
    c.text(8, 6.4, "Always ask:", 36, SOFT, B, bold=True)
    c.text(8, 4.4, "Could the same object be in\nboth practice and exam?", 52, BLUE, B * c.on(3, 1), bold=True)


if __name__ == "__main__":
    m.main()
