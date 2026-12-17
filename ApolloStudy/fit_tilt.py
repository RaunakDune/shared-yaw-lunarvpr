from match import terrain, ridge, f, angle, interp1d, d
from controls import horizon
from scipy.special import logsumexp
import numpy as np, ctypes as ct, sys
from pathlib import Path


def attitude(edge, n):
    alpha = np.rad2deg(np.arctan((np.arange(320) - 159.5) / f))
    h = np.ascontiguousarray(
        interp1d(alpha, 72 - edge)(angle) * np.cos(np.deg2rad(angle)), dtype="f"
    )
    out = np.empty((len(h) - n, n, len(d)), "f")
    op = ct.CDLL("./attitude.so").attitude
    op.restype = None
    op(ct.c_void_p(h.ctypes.data), n, len(h) - n, ct.c_void_p(out.ctypes.data))
    return out


prior = -0.5 * (d / 11) ** 2


def M(z):
    return logsumexp(z + prior, axis=-1) - logsumexp(prior)


for seed in map(int, sys.argv[1:]):
    m = np.load(f"m{seed}.npz")
    n = m["v2nv"].shape[1]
    for branch in ["perturbed", "level"]:
        Path(branch).mkdir(exist_ok=True)
        warp = np.load(f"warp{seed}.npz")
        edge = (
            warp["edge"] if branch == "perturbed" else np.load(f"f{seed}.npz")["edge"]
        )
        H = horizon(ridge(edge, n))
        A = attitude(edge, n)
        scores = {}
        for band, tag, base in [("ot", "", "f"), ("nv", "n", "n")]:
            b = (
                warp[band]
                if branch == "perturbed"
                else np.load(f"{base}{seed}.npz")["bands"]
            )
            B = terrain(b, n)
            G = sum(w * t for w, t in zip([10, 10, 6, 4], B))
            scores[tag + "shared"] = M(G + H)
            scores[tag + "corrected"] = M(G + A)
            scores[tag + "ground"] = M(G)
        pred = {
            k: np.argsort(-x, axis=1)[:, :5].astype("uint8") for k, x in scores.items()
        }
        prev = np.load(
            ("tilted" if branch == "perturbed" else "predictions") + f"/{seed}.npz"
        )
        assert (prev["shared"][:, 0] == pred["shared"][:, 0]).mean() > 0.999
        np.savez_compressed(
            f"{branch}/{seed}.npz",
            poses=m["poses"],
            cond=m["cond"],
            v2nv=prev["v2nv"],
            **pred,
        )
        print(seed, branch)
