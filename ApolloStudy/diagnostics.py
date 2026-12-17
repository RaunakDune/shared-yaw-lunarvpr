"""Exploratory checks added after the primary comparison. NumPy only."""

import numpy as np, csv, itertools
from pathlib import Path

m = np.load("labels.npz")
q, db = m["station"], m["refstation"]
stations, ids = np.unique(q, return_inverse=True)
ids = ids.reshape(-1)
ref = np.searchsorted(stations, db)
p = np.array(list(itertools.permutations(range(9))), np.int16)
groups = [
    ["A15-1", "A15-2"],
    ["A15-4", "A15-6a", "A15-ALSEP", "A15-LM"],
    ["A15-9", "A15-9a", "A15-10"],
]
g = np.array([next(j for j, v in enumerate(groups) if s in v) for s in stations])
restricted = p[(g[p] == g).all(1)]
assert len(restricted) == 288
rows = []


def trial(gallery, key, methods):
    C = np.mean(
        [
            np.bincount(9 * ids + ref[v[:, 0]], minlength=81).reshape(9, 9)
            for v in methods
        ],
        axis=0,
    )
    correct = np.mean([(q[:, None] == db[v]) for v in methods], axis=0)
    R5 = np.mean([(q[:, None] == db[v[:, :5]]).any(1) for v in methods])
    recall = lambda a: 100 * a
    row = dict(
        gallery=gallery,
        method=key,
        R1=recall(correct[:, 0].mean()),
        R5=recall(R5),
        distinct_stations_top5=np.mean([len(np.unique(s)) for v in methods for s in db[v[:,:5]]]),
        R1_unlisted=recall(correct[m["split"] == "unlisted", 0].mean()),
        R1_without_station2=recall(correct[q != "A15-2", 0].mean()),
        top_station_share=100 * C.sum(0).max() / len(q),
    )
    for k, perm in [("all", p), ("lighting", restricted)]:
        scores = C[np.arange(9), perm].sum(1)
        row[k + "_null_mean"] = 100 * scores.mean() / len(q)
        row[k + "_upper_tail"] = np.mean(scores >= np.trace(C) - 1e-9)
    rows.append(row)


for gallery in ["despina", "shaded"]:
    F = np.load(gallery + "_scores.npz")
    for group, keys in [
        ("v2nv", ["v2nv"]),
        ("v2ot", ["v2ot"]),
        ("v1mean", [f"v1s{i}nv" for i in range(3)]),
    ]:
        for method in [
            "global",
            "corrected",
            "top10",
            "independent",
            "dem",
            "literal",
            "literal_tilt",
        ]:
            if method != "top10" and keys[0] + "_" + method not in F:
                continue
            vv = []
            for k in keys:
                if method == "top10":
                    c = np.argsort(-F[k + "_global"], axis=1)[:, :10]
                    S = np.take_along_axis(F[k + "_corrected"], c, axis=1)
                    v = np.take_along_axis(c, np.argsort(-S, axis=1), axis=1)
                else:
                    v = np.argsort(-F[k + "_" + method], axis=1)
                vv.append(v)
            trial(gallery, group + "_" + method, vv)

    # Can each rendered reference find its own DEM profile at nominal orientation?
    P = np.load(gallery + "_profiles.npz")
    D = P["dem"]
    Y = P["profile"][:108]
    assert D.shape == Y.shape == (108, 256) and np.isfinite(D).all()
    err = np.sqrt(np.mean((Y[:, None] - D[None]) ** 2, axis=2))
    print(
        gallery,
        "contour nearest DEM view, station, median matched RMSE/256:",
        np.mean(err.argmin(1) == np.arange(108)),
        np.mean(db[err.argmin(1)] == db),
        np.median(err.diagonal()),
    )
with open("results/diagnostics.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

