"""Re-extract image scores on joshi. One visible GPU. No training or repository writes."""

from pathlib import Path
import sys, copy, torch, json, numpy as np
from PIL import Image

G = Path.home() / "galatea"
repo = G / "galatea-lunar-vpr"
sys.path.insert(0, str(repo / "src"))
import nets, aggregators as ag

assert torch.cuda.device_count() == 1
torch.set_grad_enabled(False)
ds = nets.DinoSalad().cuda().eval()
bb = ds.model
heads = {}


def head(R, h):
    h.load_state_dict(torch.load(R / "head.pt", map_location="cpu", weights_only=True))
    return h.cuda().eval()


for tag, folder in [
    ("v2nv", "audit_exp/runs/ft1e-4_v2_netvlad_s0"),
    ("v2ot", "audit_exp/runs/ft1e-4_v2_lam0_s0"),
    *[(f"v1s{i}nv", f"results_robust/runs/rft_netvlad_s{i}") for i in range(3)],
]:
    R = G / folder
    model = copy.deepcopy(bb)
    weights = torch.load(R / "backbone_ft.pt", map_location="cpu", weights_only=True)
    assert set(weights) == {
        k
        for k in model.state_dict()
        if k.startswith(("blocks.8.", "blocks.9.", "blocks.10.", "blocks.11.", "norm."))
    }
    model.load_state_dict(weights, strict=False)
    h = ag.NetVLADHead() if tag.endswith("nv") else ag.OTHead(mode="softmax")
    heads[tag] = (model, head(R, h))


def tokens(z, b):
    for l in b.blocks[8:]:
        z = l(z)
    z = b.norm(z)
    return z[:, 1:].transpose(1, 2).reshape(len(z), 768, 15, 20), z[:, 0]


from metrics import extract_skyline, resample_skyline
from collections import Counter
import hashlib

D = Path.home() / "apollo_bench"
r = torch.load(D / "r2r_a15.pt", map_location="cpu", weights_only=False)
views = r["views"]
assert views == json.load(open(D / "views_a15" / "views.json"))
assert len(views) == 108 and len(r["q_frames"]) == 261
vdir = [D / "views_a15" / v["name"] for v in views]
spl = json.load(open("overlap.json"))
assert all(spl[k][0] == s for k, s in zip(r["q_frames"], r["q_station"]))
meta = dict(
    station=r["q_station"],
    pan=np.array(r["q_pan"]),
    frame=np.array(r["q_frames"]),
    split=np.array([spl[k][1] for k in r["q_frames"]]),
    refstation=np.array([v["station"] for v in views]),
    view=np.array([v["name"] for v in views]),
    heading=np.array([v["heading"] for v in views]),
)
np.savez_compressed("labels.npz", **meta)
print("Models", list(r["db"]["despina"]), Counter(meta["split"]))
sources = {}
for tag, paths in [
    ("query", [D / "img" / (x + ".png") for x in r["q_frames"]]),
    ("despina", [v / "image_seed0.png" for v in vdir]),
    ("shaded", [v / "dem_sim.png" for v in vdir]),
]:
    data = {}
    dims = Counter()
    for i in range(0, len(paths), 32):
        imgs = []
        full = []
        crop = []
        for p in paths[i : i + 32]:
            sources[str(p.relative_to(D))] = hashlib.sha256(p.read_bytes()).hexdigest()
            im = Image.open(p).convert("L")
            w, h = im.size
            dims[(w, h)] += 1
            hh = int(round(w * 3 / 4))
            top = max(0, (h - hh) // 2)
            view = im.crop((0, top, w, top + hh))
            imgs.append(np.array(view.resize((560, 420), Image.BICUBIC)))
            crop.append(np.asarray(view.resize((320, 240), Image.BICUBIC), dtype="f"))
            full.append(extract_skyline(im.resize((256, 256)), sky="dark"))
        data.setdefault("profile", []).append(np.stack(full))
        img = np.stack(crop)
        j = np.argmax((img[:, :-1] + img[:, 1:]) > 22, axis=1)
        data.setdefault("edge", []).append(
            j.astype("f") + (img[np.arange(len(img))[:, None], j, np.arange(320)] < 10)
        )
        z = bb.prepare_tokens_with_masks(nets.to_rgb_tensor(imgs, (210, 280)).cuda())
        for l in bb.blocks[:8]:
            z = l(z)
        for k, (model, h) in dict(zs=(bb, ds.agg), **heads).items():
            t = tokens(z, model)
            data.setdefault(k, []).append(h(t).cpu().numpy())
            bands = torch.stack(
                [
                    t[0][:, :, l:r].mean(2)
                    for l, r in [(3, 5), (5, 7), (7, 10), (10, 15)]
                ],
                1,
            )
            data.setdefault("bands_" + k, []).append(
                bands.transpose(2, 3).half().cpu().numpy()
            )
    A = {k: np.concatenate(x) for k, x in data.items()}
    if tag == "query":
        Q = A
    else:
        for k in ["zs", "v1s0nv", "v1s1nv", "v1s2nv"]:
            key = "salad_zs" if k == "zs" else "rft_netvlad_s" + k[3]
            old = r["db"][tag][key]
            S = Q[k] @ A[k].T
            print(
                tag,
                k,
                "archive top1 agreement",
                np.mean(S.argmax(1) == old["cand"][:, 0]),
                "max diff",
                np.max(np.abs(np.take_along_axis(S, old["cand"], 1) - old["sim"])),
            )
        A["dem"] = np.stack(
            [resample_skyline(np.load(v / "skyline.npy"), 256, 1024) for v in vdir]
        )
    print(tag, dims.most_common(3), "edge near top", np.mean(A["edge"] < 3))
    np.savez(tag + ".npz", **A)
json.dump(sources, open("image_hashes.json", "w"), indent=1)
