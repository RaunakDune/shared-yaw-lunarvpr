"""Exploratory combination chosen after the comparison. No fitted weights."""

import csv
from pathlib import Path
import numpy as np


def normalize(a):
    return (a - a.mean(1, keepdims=True)) / np.maximum(a.std(1, keepdims=True), 1.0e-8)


rows = []
for mission in (16, 17):
    root = Path(".") if mission == 16 else Path("../apollo17")
    d = np.load(root / "validation.npz")
    m = np.load("metrics%d.npz" % mission)
    fit = d["has"]
    t = d["station"]

    def scores(key):
        joint = d[key]
        dog = m[key + "_dog"]
        valid = d[key + "_vis"] >= 0.1

        def hit(a):
            return (
                (d["sites"][a.argmax(1)] == target)
                & valid
                & ((a == a.max(1, keepdims=True)).sum(1) == 1)
            )

        target = t if key == "nominal" else t[fit]
        return np.stack([hit(joint), hit(dog), hit(normalize(joint) + normalize(dog))])

    h = scores("nominal")
    f = scores("film")
    h[:, fit] = f
    for k, (a, b, c) in [("film", f), ("mixed", h)]:
        rows.append(
            dict(
                mission=mission,
                subset=k,
                n=len(a),
                joint_only=sum(a & ~b),
                features_only=sum(b & ~a),
                both=sum(a & b),
                neither=sum(~a & ~b),
                fusion_hits=sum(c),
                fusion_pct=100 * c.mean(),
            )
        )
with open("fusion.csv", "w", newline="") as fp:
    w = csv.DictWriter(fp, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
