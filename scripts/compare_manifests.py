"""Compare two results/manifest_sha256.csv files from separate run_all.py runs.

    python scripts/compare_manifests.py RUN1_MANIFEST RUN2_MANIFEST

runtime_s is wall-clock time and differs between runs by nature, so CSVs with
that column are compared on their SHA256 with runtime_s dropped; every other
file is compared byte for byte.
"""
import sys

import pandas as pd


def main(a, b):
    A, B = pd.read_csv(a).fillna(""), pd.read_csv(b).fillna("")
    m = A.merge(B, on="file", how="outer", suffixes=("_1", "_2"), indicator="which")
    ok = True
    for r in m.itertuples():
        if r.which != "both":
            print(f"MISSING  {r.file} (only in run {'1' if r.which == 'left_only' else '2'})")
            ok = False
            continue
        if r.sha256_without_runtime_s_1:
            same = r.sha256_without_runtime_s_1 == r.sha256_without_runtime_s_2
            how = "identical except runtime_s" if same and r.sha256_1 != r.sha256_2 else "identical"
        else:
            same, how = r.sha256_1 == r.sha256_2, "identical"
        print(f"{'OK      ' if same else 'DIFFERS '} {r.file}  ({how if same else 'content differs'})")
        ok &= same
    print("ALL RESULT FILES REPRODUCED" if ok else "REPRODUCIBILITY CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
