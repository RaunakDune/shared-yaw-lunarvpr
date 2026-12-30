# Apollo 17 station retrieval

I used the Apollo 15 terrain solver without adjusting its scoring weights on Apollo 17. Each query competes against 11 station positions in Taurus–Littrow. The solver estimates heading, pitch and roll from a single photograph and the regional elevation model. It uses neither generated reference images nor the true camera heading.

| Input | Correct | Station Recall@1 | Equal station weight |
|---|---:|---:|---:|
| Processed scans, all | 262/575 | 45.57% | 45.88% |
| Film calibration where available, processed otherwise | 299/575 | 52.00% | 52.08% |
| Processed scans, matched subset | 121/210 | 57.62% | 60.97% |
| Rectified film, same subset | 158/210 | 75.24% | 78.00% |
| Rectified film with pitch and roll fixed | 43/210 | 20.48% | 20.13% |

All abstentions count as misses. There were 45 on the full run and two on the matched subset. Uniform station chance is 9.09%. This task is closed-set station identification. The reference coordinates do not supply ground truth for absolute camera attitude or meter-level position. The regional-only map, geography, site count and query mix differ from Apollo 15. An Apollo 17 NetVLAD gallery was not available for a matched comparison.

## Sample and calibration

The local panorama inventory contained 618 distinct Apollo 17 frame IDs. Of those, 269 had original scans on disk and 219 passed grid fitting. Restricting to the [protocol](protocol.md) yielded 575 processed frames from the nine numbered stops, the lunar module and ALSEP. Victory has no entry in the selected reference table. Of these 575 frames, 260 had raw scans and 210 passed the fiducial checks. The other 365 use the processed image in the full fallback run. This subset is selective. Even before rectification, its recall exceeded that of the full processed set.

The [Apollo Lunar Surface Journal](https://www.apollojournals.org/alsj/alsj-reseau.html) describes a 5 by 5 grid with 10 mm spacing on a 54 mm square plate. A dark-line filter detects the two arms of each cross. A periodicity search estimates lattice pitch. Robust affine fitting estimates the translation, rotation, scale and shear between film coordinates and scanner pixels. The worker receives a frame ID and image pixels only. It requires at least eight inliers and 20 mm support on both axes, among other checks. An earlier detector trial found too few grids and was replaced before station scoring.

For the matched 210 frames, 4,124 inlier marks gave a median spacing of 505.97 raw pixels per 10 mm. The median leave-one-inlier-out prediction error was 0.54 raw pixels and the 90th percentile was 1.04. These errors condition on lattice assignment and inlier selection. They do not test misindexed crosses, absolute pointing or lens distortion.

The grid center is assumed to be the principal point. Each accepted scan is sampled on a 512-pixel square spanning 54 mm. The assumed 60 mm focal length gives 568.89 pixels and a 48.46° horizontal field of view. Film marks calibrate the scan independently of terrain labels. They cannot determine the actual lens focal length by themselves.

## What explains the gain?

Across the matched images, the film pipeline gained 43 hits and lost six relative to processed input. It improved nine stations and tied two. An exploratory two-sided sign flip over all 2,048 station sign patterns gives p = 0.0039 for the frame-weighted gain. This assumes station sign symmetry. Frames from the same panorama are dependent.

The comparison changes both the source images and their calibration. In a follow-up I ran the same raw scans at a common 50.6 pixels/mm, rounded from the measured median, using the same crop size, blur and nominal focal length.

| Same 210 raw scans | Correct |
|---|---:|
| Scan center, pooled scale | 157 |
| Grid center, pooled scale | 157 |
| Per-frame affine fit, 49° projection | 148 |
| Per-frame affine fit, film projection | 158 |

The pooled scale is itself a fiducial estimate. These controls support using the raw imagery with an appropriate scale. They give little evidence for an additional benefit from the per-scan affine transform. A fresh test should estimate pooled scale on a different set of scans. The initial comparison and controls were run at different stages. See [same-scan results](same_scan.csv).

## Map and reproduction

The reference positions use [Haase et al. (2019)](https://doi.org/10.1029/2018EA000408), specifically the LRV rows in Tables 5–13 and the LM and ALSEP central station entries. They represent a stop, not each individual tripod location. The coordinates themselves draw on Apollo site mapping. I used [SLDEM2015](https://pgda.gsfc.nasa.gov/products/54) at 512 pixels per degree and traced terrain from 60 m to 45 km with lunar curvature. The inventory and raw scans came from the existing research archive on the original server. The public [dataset listing](https://huggingface.co/datasets/RonInDune/despina-apollo-surface) is not a verified byte-for-byte manifest of that archive.

Run `python evaluate.py` here with NumPy to reconstruct the tables and verify the leave-one-out residuals. [Individual frames](frames.csv), [station breakdown](stations.csv), [score summary](summary.csv) and [scan transforms](calibration.jsonl) are included. The archive stores raw hashes for accepted fits. The pose solutions in validation.npz use the site order in its sites array. Film arrays follow the frame order restricted to has. The last attitude dimension is heading, pitch and roll in degrees.

To rerun from the original images, work in a separate copy with Python, NumPy, SciPy, OpenCV, curl and GCC. Supply the research archive's pans_final.json in this folder and the original scan directories specified in calibrate.py and validate.py. The download script fetches the required latitude strip from the PDS archive. The first two steps can be skipped with the supplied maps.npz.

```bash
python regional.py
python terrain.py
python calibrate.py
g++ -O3 -ffast-math -march=native -fopenmp -shared -fPIC ../TerrainPose/solver.cpp -o solver.so
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
python validate.py
python controls.py
python evaluate.py
```

freeze.sha256 records the primary scripts and plan before station scoring. The follow-up controls are separate. No query labels were used to select camera parameters.
