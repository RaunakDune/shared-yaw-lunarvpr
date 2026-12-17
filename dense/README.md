# Does the terrain below the skyline identify an Apollo station?

The dense model recovered **509 of 1,184 photographs (42.99%)**. The original skyline solver recovered 505 (42.65%). The strongest evidence for shared pose comes from deliberately misaligning the ground predictions, which reduced the total to 448. Evidence for an improvement over the original solver remains weak.

[Pre-photo commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/f20b653) · [Frozen plan](plan.md) · [Weights](fit.json) · [Evaluation](evaluate.py) · [Post-freeze checks](checks.py)

## Station retrieval

Counts are strict first-place hits within each mission. All images remain in the denominator, including 19, 11 and 45 low-confidence skyline abstentions respectively. Apollo 15 has nine station candidates. Apollo 16 and 17 each have eleven. These missions have been evaluated in earlier studies.

| Images | Original skyline | Frozen skyline | + ridge | + rim | + lighting | Full | Rotated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apollo 15, 261 | 113 | 113 | 109 | 113 | 123 | 126 | 89 |
| Apollo 16, 348 | 93 | 93 | 88 | 93 | 82 | 86 | 73 |
| Apollo 17, 575 | 299 | 283 | 293 | 283 | 296 | 297 | 286 |
| Pooled, 1,184 | 505 | 489 | 490 | 489 | 501 | 509 | 448 |

Each single addition has its own simulation fit. The planned full versus frozen skyline comparison gained 83 and lost 63 matches. The difference was +1.69 percentage points (95% interval −0.62 to +4.23). Full beat rotated by 5.15 points (+1.60 to +8.90). We resampled stations 20,000 times within missions, retaining all images of each sampled station. The intervals do not measure variation across new missions.

**Why the two baselines differ.** Clipping standardized scores at five created first-place ties on Apollo 17. Strict scoring counts ties as misses. Removing clipping from skyline alone recovers the original ranking. Against that baseline the frozen model gained 71 and lost 67 matches, a difference of +0.34 points (−1.86 to +2.79). In post-freeze sensitivity checks, removing clipping on the skyline channel within the full model gave 510 hits. Removing all clipping gave 509. We kept the frozen result.

## Confidence

| Pooled method | Log loss | Brier | 10-bin ECE | Mean top probability | Correct above 90% |
|---|---:|---:|---:|---:|---:|
| Original ranking, simulation scale without clipping | 1.7036 | 0.6726 | 0.0371 | 0.4473 | 114/118 |
| Frozen skyline | 1.7066 | 0.6760 | 0.0407 | 0.4362 | 102/106 |
| Full | 1.6986 | 0.6745 | 0.0529 | 0.4276 | 72/73 |
| Rotated | 1.8001 | 0.7187 | 0.0492 | 0.4250 | 49/51 |

The full model produced fewer high-confidence decisions. Its log loss improved slightly against the original ranking, with a paired interval for the change of −0.0513 to +0.0378. Brier score and calibration error both worsened. These scores do not establish a calibration gain.

## Which ground cues transferred?

At the true station's fitted pose, at least ten projected ridge pixels were present in 235, 249 and 501 images respectively. The corresponding rim counts were 191, 197 and 414. Dropping the rim term after freezing, while holding the other coefficients fixed, gave 510 hits. Dropping ridge or lighting gave 498 or 501. Rim matching has no demonstrated independent benefit here.

Apollo 15 alone has a local 2 m NAC DEM blended into the regional grid out to 1.8 km. The other missions use regional SLDEM terrain sampled on a 50 m grid. The Apollo 15 improvement is consistent with better local geometry, but terrain resolution, relief, station spacing and photography all vary by mission. A paired resolution test at the same stations could isolate that explanation. The next test should also compare several plausible skyline poses per station, since selecting one pose can discard a good ground match.

## What the renderer tests

At each candidate station the skyline solver fits pitch and roll for each of 720 headings. We take the best attitude and keep it for the entire ground image. Ground evidence can change the station ranking but cannot repair an incorrect attitude. We render first intersections on a sphere from a height of 1.6 m, then project depth, terrain normals and potential crater rims into a 128 × 128 pinhole view. A buffer below the observed skyline and erosion of the predicted terrain mask reduce overlap with the sky.

* Internal ridges contribute image gradient contrast where adjacent rows show a sharp change in log depth.
* Crater candidates are depressions with higher terrain in at least 13 of 16 directions at a tested radius. Their projected annuli contribute gradient contrast. These detections have no independent crater labels. The counts below measure predicted support, not confirmed visibility.
* Lighting contributes the largest normalized correlation between bandpass image intensity and shaded terrain over eight solar azimuths and elevations of 10° and 25°. Rendering uses a square root response to positive solar incidence. Candidate images omit cast shadows.

The [fit](fit.json) uses a regularized softmax over stations. After centering, scaling and clipping, the full coefficients were 0.895 for skyline, 0.115 for ridge, 0.044 for rim and 0.629 for shading. In the separate skyline-plus-rim fit, the nonnegative rim coefficient was zero. The rotated control changes ground yaw alone by 90° and retains all full-model weights. It also changes the projected support, so it tests the complete alignment procedure.

## Simulation

New grayscale views use the [previous eight regions](../probabilistic_dem/sites.py) at 8° N, 32° N, 35° S and 86° N. Each region has twelve stations. The eastern four regions supply 288 fit images and the western four supply 288 test images. Each station has three views, each repeated with a synthetic obstruction. These pairs share camera orientation and the same perturbed map. The query renderer shifts the observer, perturbs terrain heights, samples pitch from −22° to 6° and roll from −18° to 18°, varies solar elevation from 6° to 30°, and adds approximate cast shadows, texture and noise. The matcher receives neither the angles nor the perturbed map. The two renderers share geometry and related shading assumptions, which can favor synthetic performance.

| Held-out queries | Skyline | + ridge | + rim | + lighting | Full | Rotated |
|---|---:|---:|---:|---:|---:|---:|
| Clear, 144 | 82 | 84 | 82 | 86 | 86 | 64 |
| Obstructed, 144 | 47 | 53 | 47 | 53 | 57 | 38 |
| All, 288 | 129 | 137 | 129 | 139 | 143 | 102 |

Full gained 4.86 percentage points over skyline (95% station bootstrap interval +0.35 to +9.03). Log loss fell from 1.787 to 1.614 and Brier score from 0.689 to 0.606. The intervals condition on the selected regions.

A post-freeze boundary check found that the inherited LOLA sampler wraps both coordinates at strip boundaries. Of 345,600 nominal skyline peaks, 1,552 (0.45%) were beyond the latitude pixel centers. Among 174 held-out images where the true station's nominal 32 km rays stayed inside the strip, skyline recovered 79, full 88 and rotated 64. This diagnostic retains all distractors and the original fit. Wider latitude strips would remove the artifact.

## Reproduction

Run `python evaluate.py` and `python checks.py` here with NumPy. The first script verifies the frozen manifest and reads the archived evidence. The second adds post-freeze channel and boundary diagnostics. The file ranges.npz contains the nominal ranges from each simulation bank, stacked from block 0 through 7 with the first offset. The evidence archives store pixel hashes, skyline scores, fitted angles, mean skyline confidence and two sets of ground measurements per candidate. In order, the seven measurements are ridge contrast, rim contrast, shading correlation, ridge pixels, rim pixels, light index and valid pixels.

For fresh rendering use Linux with fork multiprocessing, GCC, NumPy, SciPy, OpenCV and rasterio. Follow the [DEM setup](../probabilistic_dem/README.md) through creation of the simulation banks. Supply the regional elevation arrays, Apollo 15 local terrain and view metadata, DESPINA detector, processed grayscale PNGs and original film scans at the paths in terrain.py and measure.py. The large rasters and scans are external. In a separate copy run

~~~sh
g++ -O3 -fopenmp -fPIC -shared ../TerrainPose/solver.cpp -o solver.so
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python simulate_dense.py
python measure.py 0 1 2 3 4 5 6 7
python measure.py 15 16 17
python evaluate.py
~~~

The published fit is locked. To reproduce the fit in a separate scratch directory, copy evaluate.py and evidence0.npz through evidence7.npz there and run `python evaluate.py fit`. The manifest covers the new scripts, plan, fit and selected input arrays. It does not cover the external rasters, detector, solver binary or scans. The photo loader verifies extracted contours against archived measurements before matching.
