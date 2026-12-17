"""Evaluate only after inference. All metrics here require only NumPy."""

from inference import L, O, M, A, sites, ids, visible, links
import hashlib, numpy as np, csv, itertools
from pathlib import Path

f = 256 / np.tan(np.deg2rad(24.5))
for line in Path("setup.sha256").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
out = Path("results")
out.mkdir(exist_ok=True)


def write(name, rows):
    with open(out / (name + ".csv"), "w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


R = dict(np.load("rankings.npz"))
P = dict(np.load("sweeps.npz"))
q = L["station"]
pan = np.array([q[g[0]] for g in ids])
assert len(q) == 261 and len(pan) == 14 and all(len(set(q[g])) == 1 for g in ids)
usable = visible >= 0.1
qidx = np.searchsorted(sites, q)


def credit(x, target):
    tied = x == x.max(1, keepdims=True)
    return tied / tied.sum(1, keepdims=True)


def credit_maps(data, target):
    res = {k: credit(x, target) for k, x in data.items()}
    for k in list(res):
        if k.startswith("v1s0"):
            res[k.replace("v1s0nv", "v1mean")] = np.mean(
                [res[k.replace("v1s0", f"v1s{i}")] for i in range(3)], 0
            )
    return res


F = credit_maps(R, q)
W = credit_maps(P, pan)
F["strict"] = F["merged"] * usable[:, None]
F["fallback"] = np.where(usable[:, None], F["merged"], F["v1mean_global"])


def correct(table, truth):
    return {
        k: v[np.arange(len(truth)), np.searchsorted(sites, truth)]
        for k, v in table.items()
    }


hits = correct(F, q)
sweep = correct(W, pan)


def pct(x):
    return round(float(100 * np.mean(x)), 5)


def macro(y, t):
    return np.array([y[t == a].mean() for a in np.unique(t)])


summary = []
paired = []
per_site = []


def metrics(task, sub, mask, t, allhits, proposals, baselines):
    truth = t[mask]
    for k, x in allhits.items():
        v = x[mask]
        summary.append(
            dict(
                task=task,
                subset=sub,
                method=k,
                n=len(v),
                hits=round(v.sum(), 5),
                recall1=pct(v),
                station_macro=pct(macro(v, truth)),
            )
        )
    for k in proposals:
        for b in baselines:
            if k == b:
                continue
            d = (allhits[k] - allhits[b])[mask]
            dx = macro(d, truth)
            sizes = np.array([sum(truth == s) for s in np.unique(truth)])
            flips = np.array(list(itertools.product([-1, 1], repeat=len(dx))))

            def pval(v):
                return np.mean(abs(flips @ v) >= abs(v.sum()) - 1e-9)

            paired.append(
                dict(
                    task=task,
                    subset=sub,
                    method=k,
                    baseline=b,
                    gain_pp=pct(d),
                    station_macro_gain=pct(dx),
                    wins=sum(dx > 1e-8),
                    ties=sum(abs(dx) < 1e-8),
                    losses=sum(dx < -1e-8),
                    p_weighted=pval(dx * sizes),
                    p_macro=pval(dx),
                )
            )
    if sub == "all":
        for s in sites:
            per_site.append(
                dict(
                    task=task,
                    site=s,
                    n=sum(t == s),
                    **{k: round(x[t == s].sum(), 4) for k, x in allhits.items()},
                )
            )


for key, mask in [
    ("all", np.ones(len(q), bool)),
    ("usable", usable),
    ("without_station2", q != "A15-2"),
    ("unlisted", L["split"] == "unlisted"),
    ("train", L["split"] == "train"),
    ("val", L["split"] == "val"),
]:
    metrics(
        "photo",
        key,
        mask,
        q,
        hits,
        ["merged", "strict"],
        ["v1mean_global", "v2nv_corrected", "close", "regional", "fixed"],
    )
metrics(
    "panorama",
    "all",
    np.ones(len(ids), bool),
    pan,
    sweep,
    ["merged_pool", "merged_path"],
    [
        "v1mean_global_pool",
        "v1mean_global_path",
        "merged_pool",
        "regional_path",
        "close_path",
        "merged_reverse",
    ],
)
# Full station permutations, one fixed relabeling shared by all photographs and all seeds.
perms = np.array(list(itertools.permutations(range(9))), np.int16)
stats = []
for task, table, t, keys in [
    (
        "photo",
        F,
        q,
        ["strict", "merged", "v1mean_global", "v2nv_corrected", "close", "regional"],
    ),
    ("panorama", W, pan, ["merged_path", "merged_pool", "v1mean_global_path"]),
]:
    for key in keys:
        C = np.stack([table[key][t == s].sum(0) for s in sites])
        null = C[np.arange(9), perms].sum(1)
        stats.append(
            dict(
                task=task,
                key=key,
                observed=pct([np.trace(C) / len(t)]),
                null_mean=pct(null / len(t)),
                upper_tail=np.mean(null >= np.trace(C) - 1e-9),
            )
        )
write("summary", summary)
write("paired", paired)
write("permutation", stats)
for task in ["photo", "panorama"]:
    write(task + "_by_station", [r for r in per_site if r["task"] == task])
# Recover the maximizing orientation and individual visible terrain correspondences.
choice = R["merged"].argmax(1)
best = A["merged"].argmax(2)[np.arange(len(q)), choice]
pitch = A["pitch"][np.arange(len(q)), choice, best]
roll = A["roll"][np.arange(len(q)), choice, best]


def correspond(i):
    p, r = np.deg2rad([pitch[i], roll[i]])
    x = (18 + 5 * np.arange(96) - 255.5) / f
    y = (255.5 - O["edge"][i, :, 0]) / f
    X = x * np.cos(r) - y * np.sin(r)
    Y = x * np.sin(r) + y * np.cos(r)
    Z = np.cos(p) - np.sin(p) * Y
    az = (best[i] * 0.5 + np.rad2deg(np.arctan2(X, Z))) % 360
    el = np.rad2deg(np.arctan2(np.cos(p) * Y + np.sin(p), np.hypot(X, Z)))
    h = M["merged"][choice[i], np.rint(az * 10).astype(int) % 360]
    return np.stack((az, el, h[:, 0], h[:, 1], h[:, 2], O["edge"][i, :, 1]), 1)


cc = np.stack([correspond(i) for i in range(len(q))])
cc[~usable] = np.nan
np.savez_compressed(
    out / "correspondences.npz",
    data=cc,
    fields=[
        "bearing_deg",
        "observed_elevation_deg",
        "ridge_elevation_deg",
        "range_m",
        "height_m",
        "weight",
    ],
    frame=L["frame"],
)
rows = []
for i, s in enumerate(q):
    valid = usable[i]
    rows.append(
        dict(
            frame=L["frame"][i],
            true_site=s,
            predicted=sites[choice[i]] if valid else "abstain",
            membership=L["split"][i],
            weight=visible[i],
            yaw=best[i] * 0.5 if valid else "",
            pitch=pitch[i] if valid else "",
            roll=roll[i] if valid else "",
            margin=np.diff(np.sort(R["merged"][i])[-2:])[0],
        )
    )
write("poses", rows)
rows = []
for j, g in enumerate(ids):
    prediction = P["merged_path"][j].argmax()
    rows.append(
        dict(
            panorama=L["pan"][g[0]],
            photos=len(g),
            actual=pan[j],
            path=sites[prediction],
            pool=sites[P["merged_pool"][j].argmax()],
            reversed=sites[P["merged_reverse"][j].argmax()],
            netvlad_mean_credit=sweep["v1mean_global_path"][j],
        )
    )
write("panoramas", rows)
# Independently estimated single-frame yaw differences vs approximate optical displacements.
valid = (links[:-1, 1] >= 6) & usable[:-1] & usable[1:]
err = abs(((np.diff(best.astype("f") * 0.5) - links[:-1, 0]) + 180) % 360 - 180)
print(
    "SIFT consecutive pairs, usable pairs, median error, fraction under 5 deg",
    sum(links[:, 1] >= 6),
    sum(valid),
    np.median(err[valid]),
    np.mean(err[valid] < 5),
)
for row in summary:
    if row["subset"] == "all" and row["method"].startswith(("v1s", "v2ot")) == False:
        print(*row.values())
for row in paired:
    if row["subset"] == "all" and row["method"] in ("strict", "merged", "merged_path"):
        print(*row.values())
