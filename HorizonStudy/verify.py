"""Check archived evidence, the shared-yaw identity and the headline counts with NumPy."""

from pathlib import Path
import hashlib
import numpy as np
from evaluate import measure, main

for line in Path("protocol.sha256").read_text().splitlines():
    digest, name = line.split()
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name

d = np.arange(-28, 28.1, 0.5)
pi = np.exp(-0.5 * (d / 11) ** 2)
pi /= pi.sum()


def evidence(x):
    return np.log(np.sum(pi * np.exp(x)))


def weights(x):
    return pi * np.exp(x - evidence(x))


h = 6 * np.exp(-(((d - 9) / 3) ** 2))
for g in (h, h[::-1], np.ones_like(d)):
    gain = evidence(h + g) - evidence(h) - evidence(g)
    assert np.allclose(gain, np.log(np.sum(weights(h) * weights(g) / pi)))
assert evidence(2 * h) > evidence(h + h[::-1])
assert np.isclose(evidence(h + 1) - evidence(h), 1)

fresh = [measure(s) for s in range(3101, 3109)]


def hits(method):
    return np.stack([r[method]["r1_10m"] for r in fresh])


baseline, primary, same = map(hits, ["v2nv", "shared", "nshared"])
assert (baseline.sum(), primary.sum(), same.sum()) == (6629, 7273, 7475)
assert (primary.sum(1) > baseline.sum(1)).all()
assert (same.sum(1) > baseline.sum(1)).all()
assert (primary.sum(1) > hits("indep").sum(1)).all()
for seed in range(1001, 1004):
    for first, second in [("predictions", "level"), ("tilted", "perturbed")]:
        a = np.load(f"{first}/{seed}.npz")
        b = np.load(f"{second}/{seed}.npz")
        for key in ["poses", "cond", "v2nv", "shared", "ground"]:
            assert np.array_equal(a[key], b[key]), (seed, first, key)
main()
print(
    "Verified protocol hashes, overlap identity, headline counts and repeated controls."
)
