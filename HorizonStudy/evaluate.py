"""Run from this folder with Python + NumPy. Only the archived top-five predictions are required."""

import numpy as np, csv, itertools
from pathlib import Path

folder = Path("results")
folder.mkdir(exist_ok=True)


def save(name, records):
    with open(folder / (name + ".csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def measure(seed, directory="predictions"):
    F = np.load(f"{directory}/{seed}.npz")
    A, C = F["poses"], F["cond"]
    n = len(A) - len(C)
    assert len(C) == 7 * n
    assert np.all(A[n:].reshape(7, n, 3) == A[n : n + n])
    rows = {}
    for k in F.files:
        if k in ("poses", "cond"):
            continue
        I = F[k]
        assert I.shape == (len(C), 5) and I.max() < n
        assert np.all(np.diff(np.sort(I.astype(int), axis=1), axis=1) > 0)
        diff = A[n:, None] - A[I]
        x = np.linalg.norm(diff[:, :, :2], axis=-1)
        y = np.abs((diff[:, :, 2] + 180) % 360 - 180) < 60

        def hit(r):
            return (x < r) & y

        ok = hit(10)[:, 0]
        rows[k] = {f"r1_{r}m": hit(r)[:, 0] for r in (3, 5, 10, 20)}
        rows[k]["r5_10m"] = hit(10).any(1)
        for c in sorted(set(C)):
            rows[k][str(c)] = ok[C == c]
        rows[k]["hard_C256"] = ok[np.isin(C.astype("U2"), ["C2", "C5", "C6"])]
        rows[k]["all7"] = ok.reshape(7, n).all(0)
    return rows


def main():
    per, avg, stats = [], [], []
    for label, seeds in [
        ("fresh", range(3101, 3109)),
        ("original", range(1001, 1004)),
        ("development", [901, 2101, 2102, 2103, 2104]),
        ("tilted", range(1001, 1004)),
        ("perturbed", range(1001, 1004)),
        ("level", range(1001, 1004)),
    ]:
        runs = [
            measure(
                s, label if label in ("tilted", "perturbed", "level") else "predictions"
            )
            for s in seeds
        ]

        def stack(k, col="r1_10m"):
            return np.stack([r[k][col] for r in runs])

        for name in runs[0]:
            for s, t in zip(seeds, runs):
                per.append(
                    dict(
                        split=label,
                        seed=s,
                        method=name,
                        **{k: round(100 * v.mean(), 6) for k, v in t[name].items()},
                    )
                )
            avg.append(
                dict(
                    split=label,
                    method=name,
                    **{k: round(100 * stack(name, k).mean(), 6) for k in runs[0][name]},
                )
            )
        if label == "fresh":
            for new, old in [
                ("shared", "v2nv"),
                ("shared", "indep"),
                ("shared", "ground"),
                ("shared", "v2ot"),
                ("shared", "vote"),
                ("nshared", "v2nv"),
                ("nshared", "nindep"),
                ("nparallax", "nshared"),
                ("shared10", "v2nv"),
            ]:
                x, y = stack(new), stack(old)
                delta = 100 * (x.mean(1) - y.mean(1))
                signs = np.array(list(itertools.product([-1, 1], repeat=len(delta))))
                p = np.mean(abs(signs @ delta) >= abs(delta.sum()) - 1e-9)
                mu = delta.mean()
                hw = 2.3646242516 * delta.std(ddof=1) / np.sqrt(8)
                stats.append(
                    dict(
                        method=new,
                        against=old,
                        gain_pp=mu,
                        ci_low=mu - hw,
                        ci_high=mu + hw,
                        p_signflip=p,
                        terrains_won=int(sum(delta > 0)),
                        rescued=int((x & ~y).sum()),
                        lost=int((y & ~x).sum()),
                        successes=int(x.sum()),
                        queries=x.size,
                    )
                )
    save("terrain", per)
    save("summary", avg)
    save("paired", stats)


if __name__ == "__main__":
    main()
