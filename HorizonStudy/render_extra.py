"""Fresh terrain generation. Run once before fitting or evaluating."""

from pathlib import Path
from multiprocessing import Pool
import shutil, sys, os

out = Path(__file__).resolve().parent
repo = Path(os.environ.get("GALATEA_REPO", str(out.parent / "galatea-lunar-vpr")))
src = repo / "src"
code = (src / "lunarsim.py").read_text()
old = "alb[inn] = T._sample(T.An, Px[inn], Py[inn], T.near_origin, T.res_n) * 0.12"
assert code.count(old) == 1
if __name__ == "__main__":
    stage = out / "v2renderer"
    stage.mkdir(exist_ok=True)
    (stage / "lunarsim.py").write_text(code.replace(old, old[:-7]))
    for f in ["gen_dataset.py", "paths.py"]:
        shutil.copy2(src / f, stage / f)
sys.path.insert(0, str(out / "v2renderer"))
os.environ["GALATEA_DATA"] = str(out / "additional")
os.environ.pop("FIXED_SUN", None)
import gen_dataset as gd


def run(seed):
    n = 100 if seed < 3000 else 150
    if (Path(gd.OUT) / "test" / f"t{seed}" / "meta.json").exists():
        return f"already complete {seed}"
    return gd.job(dict(split="test", seed=seed, n_places=n))


if __name__ == "__main__":
    with Pool(8) as pool:
        for text in pool.imap_unordered(run, [*range(2101, 2105), *range(3101, 3109)]):
            print(text, flush=True)
