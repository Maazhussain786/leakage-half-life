"""Controlled near-duplicate variants: one EASY (_v1) and one HARD (_v2) per original.

Each original gets its own RNG seeded from md5(sample_id), so a variant does not
depend on processing order or on Python's per-process hash() salt.
"""
import hashlib
import os

import cv2
import numpy as np
import pandas as pd

from .config import abspath
from .data import COLUMNS


def sample_rng(sample_id):
    return np.random.default_rng(int(hashlib.md5(sample_id.encode()).hexdigest(), 16))


def jpeg(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def brightness(img, factor):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float64)
    hsv[..., 2] = np.clip(np.rint(hsv[..., 2] * factor), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def downup(img, size):
    h, w = img.shape[:2]
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def crop_resize(img, frac, rng):
    h, w = img.shape[:2]
    ch, cw = int(round(frac * h)), int(round(frac * w))
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    return cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)


def make_easy(img, rng, kinds):
    kind = kinds[int(rng.integers(len(kinds)))]
    if kind == "jpeg_q30":
        return kind, jpeg(img, 30)
    if kind == "brightness":
        lo, hi = (0.75, 0.85) if rng.random() < 0.5 else (1.15, 1.25)
        return kind, brightness(img, rng.uniform(lo, hi))
    if kind == "downup64":
        return kind, downup(img, 64)
    raise ValueError(kind)


def make_hard(img, rng, kinds):
    kind = kinds[int(rng.integers(len(kinds)))]
    if kind == "crop80":
        return kind, crop_resize(img, 0.8, rng)
    if kind == "hflip":
        return kind, cv2.flip(img, 1)
    if kind == "blur_jpeg50":
        return kind, jpeg(cv2.GaussianBlur(img, (0, 0), sigmaX=1.5, sigmaY=1.5), 50)
    raise ValueError(kind)


def build_variants(originals, cfg):
    """Write variant PNGs and return their sample-table rows (same columns)."""
    out_root = f"{cfg['data']['derived_dir']}/variants"
    rows = []
    for r in originals.itertuples(index=False):
        img = cv2.imread(abspath(r.payload), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"cannot read {r.payload}")
        rng = sample_rng(r.sample_id)
        for suffix, tier, (kind, out) in (
                ("_v1", "easy", make_easy(img, rng, cfg["variants"]["easy"])),
                ("_v2", "hard", make_hard(img, rng, cfg["variants"]["hard"]))):
            sid = r.sample_id + suffix
            rel = f"{out_root}/{tier}/{r.true_group_id}/{sid}.png"
            os.makedirs(os.path.dirname(abspath(rel)), exist_ok=True)
            cv2.imwrite(abspath(rel), out)
            rows.append({"sample_id": sid, "label": r.label, "label_name": r.label_name,
                         "true_group_id": r.true_group_id, "clip_id": r.clip_id,
                         "lineage_id": r.sample_id, "variant_type": kind, "tier": tier,
                         "partition": r.partition, "payload": rel})
    return pd.DataFrame(rows, columns=COLUMNS)
