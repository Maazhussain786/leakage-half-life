"""CORe50 sample table: frame selection, object-level partitions, metadata.

Sample-table columns (shared with the variant table):
    sample_id, label, label_name, true_group_id, clip_id, lineage_id,
    variant_type, tier, partition, payload
IDs, paths, sessions and frame numbers are bookkeeping only; they are never
model inputs.
"""
import csv
import os
import re

import numpy as np
import pandas as pd

from .config import abspath

COLUMNS = ["sample_id", "label", "label_name", "true_group_id", "clip_id",
           "lineage_id", "variant_type", "tier", "partition", "payload"]

# CORe50 layout: s{session}/o{object}/C_{SS}_{OO}_{FFF}.png
NAME_RE = re.compile(r"(?:^|/)s(\d+)/o(\d+)/C_(\d+)_(\d+)_(\d+)\.png$")


def parse_name(name):
    m = NAME_RE.search(name.replace("\\", "/"))
    if m is None:
        raise ValueError(f"not a CORe50 colour frame: {name}")
    s, o, s2, o2, f = map(int, m.groups())
    if (s, o) != (s2, o2):
        raise ValueError(f"folder/file mismatch: {name}")
    return s, o, f


def select_frames(names, sessions, step):
    """Every `step`-th frame, by position, of each (session, object) clip."""
    clips = {}
    for n in names:
        try:
            s, o, f = parse_name(n)
        except ValueError:
            continue
        if s in sessions:
            clips.setdefault((s, o), []).append((f, n))
    out = []
    for key in sorted(clips):
        out += [n for _, n in sorted(clips[key])[::step]]
    return out


def raw_frame_names(cfg):
    """All colour-frame paths relative to raw_dir, e.g. 's1/o1/C_01_01_000.png'.

    Uses the archive listing written by fetch_core50_subset.py when present, so
    the frame selection is the same whether the archive was fully unzipped or
    only the needed members were extracted.
    """
    raw_dir = abspath(cfg["data"]["raw_dir"])
    listing = os.path.join(os.path.dirname(raw_dir), "core50_128x128_listing.csv")
    if os.path.exists(listing):
        with open(listing, newline="") as f:
            return [r["member"].split("core50_128x128/", 1)[1] for r in csv.DictReader(f)]
    names = []
    for d, _, files in os.walk(raw_dir):
        rel = os.path.relpath(d, raw_dir).replace("\\", "/")
        names += [f"{rel}/{fn}" for fn in files if fn.endswith(".png")]
    return names


def object_partitions(cfg, seed):
    """Per category, shuffle its objects and assign 3 train / 1 val / 1 test."""
    rng = np.random.default_rng(seed)
    k = cfg["data"]["objects_per_category"]
    counts = cfg["data"]["partition_counts"]
    order = ["train"] * counts["train"] + ["val"] * counts["val"] + ["test"] * counts["test"]
    part = {}
    for c in range(len(cfg["data"]["categories"])):
        for name, o in zip(order, rng.permutation(np.arange(c * k + 1, c * k + k + 1))):
            part[int(o)] = name
    return part


def build_originals(cfg):
    d = cfg["data"]
    selected = select_frames(raw_frame_names(cfg), d["sessions"], d["frame_step"])
    missing = [n for n in selected if not os.path.exists(os.path.join(abspath(d["raw_dir"]), *n.split("/")))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} selected frames missing, e.g. {missing[:3]}; "
                                "run scripts/fetch_core50_subset.py")
    part = object_partitions(cfg, cfg["seed"])
    rows = []
    for rel in selected:
        s, o, f = parse_name(rel)
        cat = (o - 1) // d["objects_per_category"]
        sid = os.path.splitext(os.path.basename(rel))[0]
        rows.append({"sample_id": sid, "label": cat, "label_name": d["categories"][cat],
                     "true_group_id": f"o{o:02d}", "clip_id": f"o{o:02d}_s{s:02d}",
                     "lineage_id": sid, "variant_type": "original", "tier": "original",
                     "partition": part[o], "payload": f"{d['raw_dir']}/{rel}"})
    df = pd.DataFrame(rows, columns=COLUMNS)
    meta = frame_meta(df)
    order = np.lexsort((meta["frame"], meta["session"], meta["object"]))
    return df.iloc[order].reset_index(drop=True)


def frame_meta(df):
    """Object, session and frame number parsed from lineage_id (bookkeeping only)."""
    parts = df["lineage_id"].str.extract(r"^C_(\d+)_(\d+)_(\d+)$").astype(int)
    return pd.DataFrame({"session": parts[0].values, "object": parts[1].values,
                         "frame": parts[2].values}, index=df.index)
