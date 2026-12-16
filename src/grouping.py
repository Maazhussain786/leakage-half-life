"""Auditor groups: connected components of the predicted-duplicate graph."""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score


def connected_components(n, edges):
    """Union-find; component labels are numbered by their smallest member."""
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    roots = np.array([find(i) for i in range(n)])
    return np.unique(roots, return_inverse=True)[1]


def group_stats(groups, obj, clip, label):
    df = pd.DataFrame({"g": groups, "obj": obj, "clip": clip, "label": label})
    per = df.groupby("g").agg(size=("obj", "size"), n_obj=("obj", "nunique"), n_label=("label", "nunique"))
    return {"ari_vs_object": adjusted_rand_score(obj, groups),
            "ari_vs_clip": adjusted_rand_score(clip, groups),
            "n_groups": int(len(per)),
            "n_mixed_object_groups": int((per["n_obj"] > 1).sum()),
            "n_mixed_category_groups": int((per["n_label"] > 1).sum()),
            "n_singletons": int((per["size"] == 1).sum()),
            "largest_group": int(per["size"].max()),
            "samples_in_mixed_object_groups": int(per.loc[per["n_obj"] > 1, "size"].sum()),
            "n_true_objects": int(pd.Series(obj).nunique()),
            "n_true_clips": int(pd.Series(clip).nunique())}
