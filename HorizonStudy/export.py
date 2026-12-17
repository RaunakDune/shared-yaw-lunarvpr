"""Export top five IDs, gallery/query geometry and sun labels. No learned reranking."""

import numpy as np
from pathlib import Path
import time

out = Path("predictions")
out.mkdir(exist_ok=True)
for seed in [901, *range(2101, 2105), 1001, 1002, 1003, *range(3101, 3109)]:
    for _ in range(500):
        if Path(f"c{seed}.npz").exists():
            break
        time.sleep(3)
    time.sleep(0.3)
    m = np.load(f"m{seed}.npz")
    scores = {
        k: m[k] for k in ["v2nv", "v2ot", "zs", "rms", "h", "ground", "indep", "shared"]
    }
    scores.update(dict(np.load(f"c{seed}.npz")))
    S = scores["v2nv"]
    n = S.shape[1]
    P = m["poses"][:n]
    D = P[:, None] - P[None]
    W = (
        (np.linalg.norm(D[:, :, :2], axis=2) < 10)
        & (abs((D[:, :, 2] + 180) % 360 - 180) < 60)
    ).astype("f")
    L = np.exp((S - S.max(1, keepdims=True)) / 0.1)
    scores["vote"] = L + 0.25 * (L @ W - L)
    top = np.argsort(-S, axis=1)[:, :10]
    for k in ["shared", "nshared"]:
        v = np.full_like(S, -np.inf)
        np.put_along_axis(v, top, np.take_along_axis(scores[k], top, axis=1), axis=1)
        scores[k + "10"] = v
    assert all(np.isfinite(x).sum(1).min() >= 5 for x in scores.values())
    pred = {
        k: np.argsort(-x, axis=1, kind="stable")[:, :5].astype("uint8")
        for k, x in scores.items()
    }
    np.savez_compressed(out / f"{seed}.npz", poses=m["poses"], cond=m["cond"], **pred)
    print(seed, "exported")
