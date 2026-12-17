"""Recompute all results from station scores. NumPy is the only dependency."""

from pathlib import Path
import numpy as np, csv, hashlib, itertools, json

for line in Path("locked.sha256").read_text().splitlines():
    digest, name = line.split()
    path = Path(name) if name != "solver.cpp" else Path("../TerrainPose/solver.cpp")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name


def save(name, rows):
    with open(name + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


summary = []
paired = []
station = []
frames = []
for mission in (16, 17):
    root = Path(".") if mission == 16 else Path("../apollo17")
    v = np.load(root / "validation.npz")
    m = np.load("metrics%d.npz" % mission)
    c = np.load(root / "controls.npz")
    y = v["station"]
    sites = v["sites"]
    fit = v["has"]
    raw = v["raw"]
    assert len(set(v["frame"])) == len(y) and len(sites) == 11 and set(y) == set(sites)
    assert np.all(raw[fit])

    def pred(z, vis):
        assert np.isfinite(z).all()
        p = sites[z.argmax(1)].astype("U16")
        p[(vis < 0.1) | (np.sum(z == z.max(1, keepdims=True), axis=1) > 1)] = "abstain"
        return p

    def evaluate(group, t, table):
        for name, p in table.items():
            h = p == t
            active = np.unique(t)
            macro = np.array([h[t == s].mean() for s in active])
            summary.append(
                dict(
                    mission=mission,
                    subset=group,
                    method=name,
                    n=len(t),
                    hits=sum(h),
                    abstained=sum(p == "abstain"),
                    recall=round(100 * h.mean(), 4),
                    macro=round(100 * macro.mean(), 4),
                )
            )
            if name == "joint":
                continue
            d = (table["joint"] == t).astype(int) - h
            x = np.array([sum(d[t == s]) for s in active])
            flips = np.array(list(itertools.product([-1, 1], repeat=len(x))))
            paired.append(
                dict(
                    mission=mission,
                    subset=group,
                    against=name,
                    delta_pp=100 * d.mean(),
                    gains=sum(d > 0),
                    losses=sum(d < 0),
                    stations_won=sum(x > 0),
                    tied=sum(x == 0),
                    lost=sum(x < 0),
                    p=np.mean(abs(flips @ x) >= abs(x.sum())),
                )
            )

    def methods(key):
        vis = v[key + "_vis"]
        out = {"joint": pred(v[key], vis), "fixed": pred(v[key + "_fixed"], vis)}
        for k in ["l2", "ncc", "fit_l2", "fit_ncc", "dog"]:
            out[k] = pred(m[key + "_" + k], vis)
        return out

    nominal = methods("nominal")
    film = methods("film")
    mixed = {k: p.copy() for k, p in nominal.items()}
    for k in mixed:
        mixed[k][fit] = film[k]
    evaluate("processed", y, nominal)
    evaluate("mixed", y, mixed)
    film["processed_matched"] = nominal["joint"][fit]
    for k in ("scan_center", "grid_center", "rectified49"):
        film[k] = pred(c[k], c[k + "_vis"])
    evaluate("film", y[fit], film)
    for s in sites:
        a = y == s
        station.append(
            dict(
                mission=mission,
                station=s,
                total=a.sum(),
                raw=sum(raw[a]),
                fits=fit[a].sum(),
                processed=sum(nominal["joint"][a] == s),
                mixed=sum(mixed["joint"][a] == s),
                **{k: sum(p[y[fit] == s] == s) for k, p in film.items()},
            )
        )
    for i, x in enumerate(v["frame"]):
        frames.append(
            dict(
                mission=mission,
                frame=x,
                station=y[i],
                raw=raw[i],
                fit=fit[i],
                processed=nominal["joint"][i],
                **{k: p[i] for k, p in mixed.items()},
            )
        )
    if mission == 16:
        marks = {r["frame"]: r for r in map(json.loads, open("calibration.jsonl"))}
        e = []
        sc = []
        for x in v["frame"][fit]:
            r = marks[x]
            X = np.c_[r["mm"], np.ones(len(r["mm"]))]
            Y = np.array(r["pixels"])
            A = np.linalg.lstsq(X, Y, rcond=None)[0]
            assert np.allclose(A.T, r["matrix"])
            sc.append(np.linalg.svd(A[:2], compute_uv=False).mean() * 10)
            for j in range(len(X)):
                sel = np.arange(len(X)) != j
                err = np.linalg.norm(
                    X[j] @ np.linalg.lstsq(X[sel], Y[sel], rcond=None)[0] - Y[j]
                )
                assert abs(err - r["residual"][j]) < 1e-4
                e.append(err)
        print(
            "raw, fitted, marks, median spacing, median and P90 residual:",
            sum(raw),
            sum(fit),
            len(e),
            np.median(sc),
            np.percentile(e, [50, 90]),
        )
save("summary", summary)
save("paired", paired)
save("stations", station)
save("frames", frames)
