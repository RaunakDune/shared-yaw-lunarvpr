"""Exploratory camera calibration sensitivity, no per-frame selection."""

import register as r
import numpy as np

out = {}
for deg in (47, 51):
    r.f = 256 / np.tan(np.deg2rad(deg / 2))
    a = r.run(r.m["merged"], r.o["edge"])
    out["fov" + str(deg)] = a[:, :, :, 0].max(2)
np.savez("lens.npz", **out)
