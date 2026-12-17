"""Image-only scoring. Ground truth lives in a separate archive and is not loaded here."""

from match import ridge, terrain, f, d, interp1d, threadpool_limits
from controls import horizon
from fit_tilt import attitude, M
import numpy as np
import ctypes as ct


def camera_profile(edge, n, op):
    assert edge.shape[1] == 256 and np.isfinite(edge).all()
    focal = 128 / np.tan(np.deg2rad(24.5))
    alpha = np.rad2deg(np.arctan((np.arange(256) - 127.5) / focal))
    grid = np.arange(-24.25, 24.5, 0.5)
    h = np.ascontiguousarray(
        interp1d(alpha, (128 - edge) * f / focal)(grid) * np.cos(np.deg2rad(grid)),
        dtype="f",
    )
    assert h.shape == (len(edge), 98) and len(d) == 113
    out = np.empty(
        (len(h) - n, n, len(d), 7) if op == "ridge" else (len(h) - n, n, len(d)),
        dtype="f",
    )
    fn = getattr(ct.CDLL("./" + op + "49.so"), op)
    fn.restype = None
    fn(ct.c_void_p(h.ctypes.data), n, len(h) - n, ct.c_void_p(out.ctypes.data))
    return horizon(out.transpose(3, 0, 1, 2)) if op == "ridge" else out


def angular(bands, n):
    step = 49 / 20
    a = np.rad2deg(np.arctan((np.arange(20) - 9.5) * np.tan(np.deg2rad(24.5)) / 10))
    grid = (np.arange(20) - 9.5) * step
    b = bands.astype("f")
    b -= b[:n].mean(0)
    b = interp1d(a, b, axis=2, fill_value="extrapolate")(grid).astype("f")
    b /= np.maximum(1.0e-6, np.linalg.norm(b, axis=-1, keepdims=True))
    scores = []
    for i in range(4):
        B = b[:, i].copy()
        S = []
        with threadpool_limits(limits=4, user_api="blas"):
            for k in range(-12, 13):
                q = B[n:, max(k, 0) : min(20, 20 + k)]
                ref = B[:n, max(-k, 0) : min(20, 20 - k)]
                S.append((q.reshape(len(q), -1) @ ref.reshape(n, -1).T) / q.shape[1])
        scores.append(
            interp1d(np.arange(-12, 13) * step, np.stack(S, -1))(d).astype("f")
        )
    return np.stack(scores)


def combine(B):
    return sum(w * t for t, w in zip(B, [10, 10, 6, 4]))


Q = np.load("query.npz")
for gallery in ["despina", "shaded"]:
    R = np.load(gallery + ".npz")
    n = len(R["edge"])
    edges = np.concatenate([R["edge"], Q["edge"]])
    U = horizon(ridge(edges, n))
    V = attitude(edges, n)
    profiles = np.concatenate([R["profile"], Q["profile"]])
    H = camera_profile(profiles, n, "ridge")
    A = camera_profile(profiles, n, "attitude")
    good = np.isfinite(R["dem"]).all(1)
    geo = np.concatenate(
        [np.where(good[:, None], R["dem"], R["profile"]), Q["profile"]]
    )
    print(gallery, "DEM fallback views", (~good).sum())
    D = camera_profile(geo, n, "attitude")
    scores = {"image_contour": M(A), "dem_contour": M(D)}
    for k in ["v2nv", "v2ot", "zs", "v1s0nv", "v1s1nv", "v1s2nv"]:
        b = np.concatenate([R["bands_" + k], Q["bands_" + k]])
        G = combine(angular(b, n))
        full = {
            "global": Q[k] @ R[k].T,
            "bands": M(G),
            "shared": M(G + H),
            "independent": M(G) + M(A),
            "corrected": M(G + A),
            "dem": M(G + D),
            "reverse": M(G[:, :, ::-1] + A),
        }
        if k in ["v2nv", "v2ot"]:
            T = combine(terrain(b, n))
            full.update(literal=M(T + U), literal_tilt=M(T + V))
        for key, v in full.items():
            assert np.isfinite(v).all() and v.shape == (261, 108)
            scores[k + "_" + key] = v
        print(gallery, k, flush=True)
    np.savez_compressed(gallery + "_scores.npz", **scores)
    np.savez_compressed(
        gallery + "_profiles.npz", profile=profiles, dem=R["dem"], edge=edges
    )
