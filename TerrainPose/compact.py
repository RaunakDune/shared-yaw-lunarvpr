import numpy as np

scores = {}
for name in ["merged", "close", "regional"]:
    a = np.load(name + ".npy")
    scores[name] = a[:, :, :, 0].astype("f")
    if name == "merged":
        for i, key in enumerate(["pitch", "roll", "noprior", "fixed"], 1):
            scores[key] = a[:, :, :, i].astype("f")
np.savez_compressed("pose_grid.npz", **scores)
