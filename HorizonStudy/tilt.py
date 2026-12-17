"""Exploratory image-space perturbation on the historical benchmark, never used for tuning."""

from pathlib import Path
import numpy as np, cv2, sys, json, torch
from PIL import Image
from match import terrain, ridge, summarize, f

G = Path.home() / "galatea"
sys.path.insert(0, str(G / "galatea-lunar-vpr" / "src"))
import nets, aggregators as ag

assert torch.cuda.device_count() == 1
torch.set_grad_enabled(False)
cv2.setNumThreads(1)
bb = nets.DinoSalad().model.cuda().eval()
import copy

nv = copy.deepcopy(bb)
head = ag.NetVLADHead().cuda().eval()
for m, k in [(bb, "lam0"), (nv, "netvlad")]:
    folder = G / "audit_exp" / "runs" / ("ft1e-4_v2_" + k + "_s0")
    m.load_state_dict(
        torch.load(folder / "backbone_ft.pt", map_location="cpu", weights_only=True),
        strict=False,
    )
head.load_state_dict(
    torch.load(folder / "head.pt", map_location="cpu", weights_only=True)
)
K = np.array([[f, 0, 159.5], [0, f, 71.5], [0, 0, 1]])


def rotate(img, p, r):
    p, r = np.deg2rad([p, r])
    cp, sp, cr, sr = np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    R = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]]) @ np.array(
        [[1, 0, 0], [0, cp, -sp], [0, sp, cp]]
    )
    return cv2.warpPerspective(
        img, K @ R @ np.linalg.inv(K), (320, 240), borderMode=cv2.BORDER_REPLICATE
    )


def last(z, b):
    for block in b.blocks[8:]:
        z = block(z)
    z = b.norm(z)
    return z[:, 1:].transpose(1, 2).reshape(len(z), 768, 15, 20), z[:, 0]


for seed in [1001, 1002, 1003][int(sys.argv[1]) :: 2]:
    root = G / "data_v2" / "test" / f"t{seed}"
    m = json.load(open(root / "meta.json"))
    n = len(m["db"])
    rng = np.random.default_rng(seed + 72000)
    offsets = rng.choice([-1, 1], size=(n, 2)) * [2.5, 1.5]
    rows = m["db"] + m["q"]
    bands = []
    nvlist = []
    nvband = []
    edges = []
    for i in range(0, len(rows), 32):
        imgs = []
        for a in rows[i : i + 32]:
            x = np.array(Image.open(root / a["file"]))
            imgs.append(rotate(x, *offsets[a["place"]]) if "cond" in a else x)
        z = bb.prepare_tokens_with_masks(nets.to_rgb_tensor(imgs, (210, 280)).cuda())
        for block in bb.blocks[:8]:
            z = block(z)
        pair = last(z, nv)
        nvlist.append(head(pair).cpu().numpy())
        nb = torch.stack(
            [
                pair[0][:, :, l:r].mean(2)
                for l, r in [(3, 5), (5, 7), (7, 10), (10, 15)]
            ],
            1,
        )
        nvband.append(nb.transpose(2, 3).half().cpu().numpy())
        t = last(z, bb)[0]
        b = torch.stack(
            [t[:, :, l:r].mean(2) for l, r in [(3, 5), (5, 7), (7, 10), (10, 15)]], 1
        )
        bands.append(b.transpose(2, 3).half().cpu().numpy())
        img = np.stack(imgs).astype("f")
        j = np.argmax((img[:, :-1] + img[:, 1:]) > 22, axis=1)
        edges.append(
            j.astype("f") + (img[np.arange(len(img))[:, None], j, np.arange(320)] < 10)
        )
    X = np.concatenate(nvlist)
    np.savez(
        f"warp{seed}.npz",
        edge=np.concatenate(edges),
        nv=np.concatenate(nvband),
        ot=np.concatenate(bands),
    )
    if "--cache" in sys.argv:
        continue
    B = terrain(np.concatenate(bands), n)
    S = summarize(ridge(np.concatenate(edges), n), B)
    scores = {
        "v2nv": X[n:] @ X[:n].T,
        **{k: S[k] for k in ["shared", "indep", "ground", "h"]},
    }
    ref = np.load(f"m{seed}.npz")
    Path("tilted").mkdir(exist_ok=True)
    np.savez_compressed(
        f"tilted/{seed}.npz",
        poses=ref["poses"],
        cond=ref["cond"],
        **{k: np.argsort(-x, axis=1)[:, :5].astype("uint8") for k, x in scores.items()},
    )
    print(seed, "tilted")
