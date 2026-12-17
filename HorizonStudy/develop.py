import numpy as np

for seed in [901, 2101, 2102, 2103, 2104]:
    f = np.load(f"m{seed}.npz")
    n = f["v2nv"].shape[1]
    a = f["poses"]
    d = np.linalg.norm(a[n:, None, :2] - a[None, :n, :2], axis=-1)
    y = abs((a[n:, None, 2] - a[None, :n, 2] + 180) % 360 - 180) < 60

    def score(s):
        j = np.argmax(s, axis=1)
        return round(100 * np.mean(((d < 10) & y)[np.arange(len(j)), j]), 1)

    print(
        seed,
        {
            k: score(f[k])
            for k in [
                "zs",
                "v2nv",
                "v2ot",
                "rms",
                "h",
                "u",
                "v",
                "sd",
                "dot",
                "ground",
                "shared",
                "indep",
                "b0joint",
                "b4joint",
            ]
        },
    )
    for k in ["h", "shared", "indep"]:
        print(k, [score(f[k] + i * f["v2ot"]) for i in (2, 5, 10, 20, 40, 80)])
