"""Reproduce station retrieval from stored query-by-view scores. NumPy only."""

from pathlib import Path
import itertools, csv, numpy as np, math, hashlib

out = Path("results")
out.mkdir(exist_ok=True)
for line in Path("setup.sha256").read_text().splitlines():
    digest, fname = line.split()
    assert hashlib.sha256(Path(fname).read_bytes()).hexdigest() == digest
m = np.load("labels.npz")
db, q, pan, split = m["refstation"], m["station"], m["pan"], m["split"]
S = np.unique(q)
assert (
    len(S) == 9
    and len(np.unique(pan)) == 14
    and len(np.unique(m["frame"])) == len(q) == 261
)
assert all(sum(db == s) == 12 for s in S)
assert [sum(split == k) for k in ["train", "val", "unlisted"]] == [98, 22, 141]
assert all(len(np.unique(q[pan == p])) == 1 for p in np.unique(pan))


def write(name, rows):
    with open(out / (name + ".csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def percent(x):
    return round(100 * np.mean(x), 5)


def measurements(a, sel):
    return np.array([np.mean(a[(q == s) & sel]) for s in S if np.any((q == s) & sel)])


summary = []
station = []
pairs = []
frames = []
for gallery in ["despina", "shaded"]:
    data = np.load(gallery + "_scores.npz")
    preds = {k: np.argsort(-data[k], axis=1, kind="stable")[:, :5] for k in data}
    top1 = {k: (db[v[:, 0]] == q).astype(float) for k, v in preds.items()}
    top5 = {k: (db[v] == q[:, None]).any(1).astype(float) for k, v in preds.items()}
    for suffix in [
        "global",
        "corrected",
        "shared",
        "independent",
        "bands",
        "dem",
        "reverse",
    ]:
        for a in [top1, top5]:
            a["v1mean_" + suffix] = np.mean(
                [a[f"v1s{i}nv_" + suffix] for i in range(3)], axis=0
            )
    for i in range(len(q)):
        row = dict(
            gallery=gallery,
            frame=m["frame"][i],
            pan=pan[i],
            station=q[i],
            membership=split[i],
        )
        for k, v in preds.items():
            row[k] = db[v[i, 0]]
        frames.append(row)
    for group in ["all", "unlisted", "train", "val"]:
        mask = split == group if group != "all" else np.ones(len(q), bool)
        for k, x in top1.items():
            a = measurements(x, mask)
            summary.append(
                dict(
                    gallery=gallery,
                    subset=group,
                    method=k,
                    queries=mask.sum(),
                    stations=len(a),
                    hits=round(x[mask].sum(), 3),
                    R1=percent(x[mask]),
                    macroR1=percent(a),
                    R5=percent(top5[k][mask]),
                    macroPanR1=percent(
                        [np.mean(x[mask & (pan == p)]) for p in np.unique(pan[mask])]
                    ),
                )
            )
        if group in ["all", "unlisted"]:
            for s in S:
                z = mask & (q == s)
                if not z.any():
                    continue
                station.append(
                    dict(
                        gallery=gallery,
                        subset=group,
                        station=s,
                        queries=z.sum(),
                        pans=len(np.unique(pan[z])),
                        **{k: round(x[z].sum(), 3) for k, x in top1.items()},
                    )
                )
            for b in ["v2nv", "v2ot", "v1mean", "zs"]:
                for mth, ctrl in [
                    ("corrected", "global"),
                    ("corrected", "independent"),
                    ("corrected", "bands"),
                    ("shared", "global"),
                    ("dem", "global"),
                    ("literal", "global"),
                    ("literal_tilt", "global"),
                ]:
                    if b + "_" + mth not in top1:
                        continue
                    x, y = top1[b + "_" + mth], top1[b + "_" + ctrl]
                    delta = x - y
                    a = measurements(delta, mask)
                    flips = np.array(list(itertools.product([-1, 1], repeat=len(a))))

                    def p(v):
                        return np.mean(abs(flips @ v) >= abs(v.sum()) - 1.0e-9)

                    counts = np.array(
                        [sum((q == s) & mask) for s in S if np.any((q == s) & mask)]
                    )
                    pairs.append(
                        dict(
                            gallery=gallery,
                            subset=group,
                            backbone=b,
                            method=mth,
                            against=ctrl,
                            gained=round(np.maximum(delta[mask], 0).sum(), 3),
                            lost=round(np.maximum(-delta[mask], 0).sum(), 3),
                            gain_pp=percent(delta[mask]),
                            macro_pp=percent(a),
                            station_wins=sum(a > 1e-10),
                            station_ties=sum(abs(a) < 1e-10),
                            station_losses=sum(a < -1e-10),
                            p_signflip_weighted=p(a * counts),
                            p_signflip_macro=p(a),
                        )
                    )
write("summary", summary)
write("station_hits", station)
write("paired", pairs)
write("predictions", frames)
print("Chance R1 and R5", 100 / 9, 100 * (1 - math.comb(96, 5) / math.comb(108, 5)))
for g in ["despina", "shaded"]:
    print(g, "R1 | macro | R5 | unlisted R1")
    for k in [
        "v2nv_global",
        "v2nv_literal",
        "v2nv_literal_tilt",
        "v2nv_shared",
        "v2nv_corrected",
        "v2nv_independent",
        "v2nv_bands",
        "v2nv_dem",
        "v2nv_reverse",
        "image_contour",
        "dem_contour",
        "v2ot_global",
        "v2ot_corrected",
        "v1mean_global",
        "v1mean_corrected",
        "zs_global",
        "zs_corrected",
    ]:
        a, u = [
            r
            for r in summary
            if r["gallery"] == g
            and r["method"] == k
            and r["subset"] in ("all", "unlisted")
        ]
        print(k, *[round(x, 2) for x in [a["R1"], a["macroR1"], a["R5"], u["R1"]]])
