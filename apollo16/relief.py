"""Exploratory map-only diagnostic. No photographs or query labels."""

import numpy as np
from pathlib import Path
import csv

rows = []
for root in [Path("."), Path("../apollo17")]:
    M = np.load(root / "maps.npz")
    # A 45 degree window centered at each of 720 trial headings.
    offsets = np.arange(-225, 225, 5)
    angle = 5 * np.arange(720)[:, None] + offsets[None, :]
    basis = np.stack([np.ones(len(offsets)), offsets], axis=1)
    for site, H in zip(M["station"], M["regional"]):
        rays = H[angle % 3600, 0]
        residual = rays - rays @ np.linalg.pinv(basis).T @ basis.T
        std = np.sqrt(np.mean(residual**2, axis=1))
        rows.append(
            dict(
                station=site,
                median_relief_deg=np.median(std),
                below_025_deg=np.mean(std < 0.25),
                median_range_m=np.median(H[:, 1]),
            )
        )
    print(
        root,
        np.median([r["median_relief_deg"] for r in rows[-11:]]),
        np.mean([r["below_025_deg"] for r in rows[-11:]]),
    )
with open("relief.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
