"""Verify controls, strict comparisons and orientation tests from the packaged arrays."""

from inference import *
import csv

out = Path("results")
q = L["station"]
ok = visible >= 0.1
assert ok.sum() == 242
R = dict(np.load("rankings.npz"))
R.update(dict(np.load("lens.npz")))
for s in ["merged", "close", "regional", "fixed", "noprior"]:
    assert np.allclose(R[s][ok], A[s][ok].max(2))
assert len(np.unique(L["frame"])) == 261
truth = q[:, None] == sites[None, :]
rows = []
for key in ["merged", "close", "regional", "fixed", "noprior", "fov47", "fov51"]:
    v = R[key]
    assert np.all((v == v.max(1, keepdims=True)).sum(1)[ok] == 1)
    hit = (sites[v.argmax(1)] == q) & ok
    rows.append(
        dict(
            method=key,
            correct=hit.sum(),
            total=len(q),
            strict_pct=100 * hit.mean(),
            visible_pct=100 * hit.sum() / sum(ok),
        )
    )
with open(out / "controls.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
print(rows)
assert rows[0]["correct"] == 113
D = np.load("synthetic.npz")
valid = D["coverage"] >= 0.1
T, Y = D["truth"], D["estimated"]
hit = valid & (T[:, 0] == Y[:, 0])
err = abs((Y[hit, 1:] - T[hit, 1:] + 180) % 360 - 180)
print(
    "Known pose simulation",
    len(T),
    sum(valid),
    sum(hit),
    np.percentile(err, [50, 90], axis=0),
)
assert sum(hit) == 180
print("Fraction higher than local", np.mean(M["merged"][:, :, 0] > M["close"][:, :, 0]))
# Export the panorama path at the inferred site and attitude at each heading.
A = {key:A[key] for key in ("pitch","roll")}
P = np.load("sweeps.npz")["merged_path"]
C = np.load("courses.npz")["merged"]
with open(out / "sweep_poses.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["frame", "predicted_station", "yaw", "pitch", "roll", "evidence"])
    for k, g in enumerate(ids):
        s = P[k].argmax()
        for i in g:
            j = C[i, s]
            w.writerow(
                [
                    L["frame"][i],
                    sites[s],
                    0.5 * j,
                    A["pitch"][i, s, j] if ok[i] else "",
                    A["roll"][i, s, j] if ok[i] else "",
                    "visual" if ok[i] else "path only",
                ]
            )

