"""Positive control using the inverse projection to synthesize visible rays for known poses."""

from register import m, run, f
import numpy as np

rng = np.random.default_rng(24079)
cases = []
for i in range(9):
    for y in np.arange(0.0, 360.0, 15.0):
        pitch = rng.uniform(-15, -5)
        roll = rng.uniform(-7, 7)
        psi = y + rng.uniform(-6, 6)
        diff = np.arange(-31, 31, 0.025)
        h = np.interp(
            (psi + diff) % 360, np.arange(3600) * 0.1, m["merged"][i, :, 0], period=360
        )
        pr, rr, a, el = map(np.deg2rad, (pitch, roll, diff, h))
        # Transform a sampled lunar horizon from world to camera.
        X = np.sin(a) * np.cos(el)
        Z = np.cos(a) * np.cos(el)
        V = np.sin(el)
        Y = V * np.cos(pr) - Z * np.sin(pr)
        z = V * np.sin(pr) + Z * np.cos(pr)
        x = X * np.cos(rr) + Y * np.sin(rr)
        ycam = Y * np.cos(rr) - X * np.sin(rr)
        col = 255.5 + f * x / z
        row = 255.5 - f * ycam / z
        order = col.argsort()
        r = np.interp(18.0 + 5 * np.arange(96), col[order], row[order])
        mask = (r > 5) & (r < 505)
        cases.append(
            (i, psi % 360, pitch, roll, np.stack([r + rng.normal(0, 0.6, 96), mask], 1))
        )
a = run(m["merged"], np.stack([c[4] for c in cases]))
truth = np.array([c[:4] for c in cases])
coverage = np.array([c[4][:, 1].mean() for c in cases])
s = a[:, :, :, 0].max(2).argmax(1)
j = np.arange(len(s))
k = a[j, s, :, 0].argmax(1)
output = np.stack((s, k * 0.5, a[j, s, k, 1], a[j, s, k, 2]), 1)
np.savez("synthetic.npz", truth=truth, estimated=output, coverage=coverage)
valid = coverage >= 0.1
ok = valid & (s == truth[:, 0])
diff = abs((output[ok] - truth[ok] + 180) % 360 - 180)
print("total, usable, hits", len(s), valid.sum(), ok.sum())
print(
    "median and p90 abs pose error when correct",
    np.percentile(diff[:, 1:], [50, 90], axis=0),
)
