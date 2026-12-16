"""Check that every number in the report section can be traced to a saved file.

    python scripts/check_report_numbers.py report/midterm_image_section.md

Each numeric token before the References heading is matched against values in
results/**/*.csv, results/results_table.md, data/samples_*.csv counts and
config.yaml, under the roundings the report uses (raw, x100 as %, 0-3
decimals). Unmatched tokens are listed for manual review.
"""
import os
import re
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def forms(v):
    out = set()
    for x in (v, 100 * v):
        for d in range(4):
            out.add(f"{x:.{d}f}")
            out.add(f"{abs(x):.{d}f}")
            out.add(f"{x:,.{d}f}")
    return out


def allowed_values():
    vals = set()
    for d, _, files in os.walk(os.path.join(ROOT, "results")):
        for f in files:
            p = os.path.join(d, f)
            if f.endswith(".csv"):
                df = pd.read_csv(p)
                for c in df.columns:
                    for v in pd.to_numeric(df[c], errors="coerce").dropna():
                        vals |= forms(float(v))
                vals |= forms(float(len(df)))
            elif f.endswith(".md"):
                vals |= set(re.findall(r"\d[\d,]*\.?\d*", open(p, encoding="utf-8").read()))
    for name in ("samples_originals", "samples_variants"):
        df = pd.read_csv(os.path.join(ROOT, "data", f"{name}.csv"))
        vals |= forms(float(len(df)))
        for c in ("true_group_id", "clip_id", "label"):
            vals |= forms(float(df[c].nunique()))
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            vals.update(forms(float(x)))
    walk(yaml.safe_load(open(os.path.join(ROOT, "config.yaml"))))
    return vals


def main(path):
    text = open(path, encoding="utf-8").read()
    text = re.split(r"\n#+\s*\d*\.?\s*References", text)[0]
    ok = allowed_values()
    tokens = re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)
    missing = sorted({t.rstrip(",") for t in tokens if t.rstrip(",") not in ok},
                     key=lambda s: float(s.replace(",", "")))
    print(f"{len(tokens)} numeric tokens; {len(missing)} not found in results/config:")
    for t in missing:
        ctx = re.search(r".{0,40}(?<![\w.])" + re.escape(t) + r".{0,40}", text)
        print(f"  {t!r:>10}  ...{ctx.group(0) if ctx else ''}...")


if __name__ == "__main__":
    main(sys.argv[1])
