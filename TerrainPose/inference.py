"""Per-station rankings and joint heading paths. No true query station labels are read."""

import numpy as np
from pathlib import Path

L = np.load("labels.npz")
O = np.load("observations.npz")
M = np.load("maps.npz")
A = np.load("pose_grid.npz")
V = np.load("despina_scores.npz")
sites = M["station"]
groups = list(dict.fromkeys(L["pan"]))
ids = [np.flatnonzero(L["pan"] == k) for k in groups]
visible = O["edge"][:, :, 1].mean(1)
links = O["links"]


def standardize(z):
    mean = z.mean((1, 2), keepdims=True)
    std = z.std((1, 2), keepdims=True)
    return (z - mean) * 2 / np.maximum(std, 1.0e-6)


def paths(z, reverse=False):
    """Max-sum over a 0.5 degree circular grid with a truncated Gaussian transition."""
    K = z.shape[-1]
    assert K == 720
    allbest = []
    trajectories = np.zeros((len(z), len(sites)), dtype="i2")
    j = np.arange(K)
    row = np.arange(len(sites))
    for g in ids:
        score = z[g[0]].copy()
        store = []
        for prev, cur in zip(g, g[1:]):
            delta, n = links[prev]
            if reverse:
                delta = -delta
            assert cur == prev + 1
            imax = score.argmax(1)
            best = score[row, imax][:, None]
            back = np.broadcast_to(imax[:, None], score.shape).copy()
            if n >= 6:
                # For each end angle, only the interior of the cap can improve the global transition.
                best = np.broadcast_to(best - 6.0, score.shape).copy()
                mid = round(2 * delta)
                for offset in range(mid - 25, mid + 26):
                    v = (
                        np.roll(score, offset, axis=1)
                        - 0.5 * ((0.5 * offset - delta) / 3.5) ** 2
                    )
                    win = v > best
                    back = np.where(win, (j - offset) % K, back)
                    np.maximum(best, v, out=best)
            score = z[cur] + best
            store.append(back.astype("i2"))
        allbest.append(score.max(1) / len(g))
        trajectories[g[-1]] = score.argmax(1)
        for prev, cur, back in reversed(list(zip(g, g[1:], store))):
            trajectories[prev] = back[row, trajectories[cur]]
    return np.stack(allbest), trajectories


def descriptor(key):
    # Reference headings are known, true query headings are not.
    a = V[key]
    ix = np.stack([np.flatnonzero(L["refstation"] == s) for s in sites])
    assert np.all(L["heading"][ix] == np.arange(12) * 30)
    return a[:, ix]


def main():
    singles = {}
    pans = {}
    course = {}
    names = [
        "v1s0nv_global",
        "v1s1nv_global",
        "v1s2nv_global",
        "v2nv_global",
        "v2nv_corrected",
        "v2ot_corrected",
    ]
    for name in ["merged", "close", "regional", "fixed", "noprior", *names]:
        geo = name not in names
        a = A[name] if geo else descriptor(name)
        singles[name] = a.max(2)
        z = standardize(a)
        if geo:
            z *= np.minimum(1.0, visible[:, None, None] / 0.55)
            singles[name][visible < 0.1] = 0.0
            z[visible < 0.1] = 0.0
        else:
            # Circular linear interpolation gives the existing descriptor scores on the same heading grid.
            t = np.arange(720) / 60
            j = t.astype(int)
            w = (t - j).astype("f")
            z = (1 - w) * z[:, :, j] + w * z[:, :, (j + 1) % 12]
        pans[name + "_pool"] = np.stack([z[g].max(2).mean(0) for g in ids])
        pans[name + "_path"], course[name] = paths(z)
        if name in ("merged", "close", "regional"):
            pans[name + "_reverse"], _ = paths(z, True)
    np.savez_compressed("rankings.npz", **singles)
    np.savez_compressed("sweeps.npz", **pans)
    np.savez_compressed("courses.npz", **course)


if __name__ == "__main__":
    main()
