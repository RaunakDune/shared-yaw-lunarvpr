# Do local elevations help identify a station?

[Pre-evaluation commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/60bffb2) · [Protocol](plan.md) · [Simulation decisions](simulation.csv) · [Apollo decisions](apollo.csv)

**Joint fitting changed two Apollo 15 decisions, correcting one and losing one.** It tied flat ground and the earlier pivot model at 46/52. The simulated depth benefit did not yield a measurable station recognition gain.

## Method

The [previous experiment](../pivot_ba/README.md) sent relative camera rotations to a DEM skyline search. Here each candidate station also has to explain the motion of points on the nearby ground. We start from the previous solution for every station and each of five observer offsets (center, north, east, south and west by 60 m). Within a panorama the estimated pivot radius stays fixed. Camera rotations and the associated translated centers, landmark ranges, map coordinates and the common station-offset hypothesis are optimized together in a finite search.

For camera $i$, let $R_i$ map row rays to world coordinates, and let $C_i$ be the fitted radius times its horizontal forward unit vector. A feature with measured bearing $x$ and range $t$ proposes a world point $P=C_i+t x R_i$ relative to the pivot. For a second observation $y$ in the next frame, we use

$$
L(t)=\frac{\|\mathrm{unit}(P-C_{i+1})-yR_{i+1}\|^2}{0.006^2}
+\frac{[D(o)+1.6+P_y-D(o+P_{xz})]^2}{(0.15+0.028t)^2}.
$$

Here $D$ is bilinearly interpolated terrain height, $o$ the observer offset and $y$ as a subscript denotes vertical. We maximize $1/(1+L)$ over eight inverse-range proposals centered around the flat-ground prediction, including a 160 m endpoint. This profiles out depth, so the remaining factor couples adjacent poses. We average over landmarks per edge and add the weighted score to the existing silhouette, relative rotation and offset terms. Dynamic programming finds the best path among seven poses per frame (unchanged or ±0.25° along one rotation coordinate). This is a local discrete solution. It cannot explore arbitrary camera translations or recover from a distant initial heading.

We keep the prior training split and take the first adjacent pair per eligible training track, at most ten per edge. Eligibility requires usable skyline measurements and at least four shared tracks. Longer tracks still inform the initial pivot fit. Each two-view factor has a single depth. The soft surface constraint permits deviations from the DEM and does not enforce first-hit visibility. The fixed control scores the same depths without changing the initial poses. The flat control uses the observer's ground height everywhere. The reversed control reflects local terrain around the observer in both horizontal axes while keeping the original skyline.

## Simulation and calibration

We reused the panorama poses, textured skyline observations, position errors and spatially correlated perturbed query DEMs. We projected synthetic points 2–85 m away on that surface with additional relief, variable eye height, camera jitter, image noise and outliers. The feature tracks are simulated separately from the skyline pixels. The retrieval maps omit the query perturbations. The simulation does not model feature occlusion or reproduce Apollo feature selection.

Four even terrain blocks (48 sweeps) selected weight 6, the largest tested, by calibrated log loss from 0.5, 2 and 6. Each method got its own simulation temperature. Four odd blocks (48 sweeps) were held out. On these, median sweep-level absolute relative range error at the winning pose was 42.1% with the DEM and 65.3% on flat ground. Median rotation errors were 0.783° and 0.808°. Both identified 48/48 stations. One additional hit over the pivot baseline provides little information about performance on harder cases.

## Frozen results

The Apollo set comprises 1,184 photographs in 52 known sweeps at 31 stations. Each sweep produces one decision within a known mission. Previous experiments used the same photographs. The code, inputs and calibration were sealed before this test. All confidence metrics below are for Apollo. Lower log loss, multiclass Brier and ten-bin expected calibration error (ECE) are better.

| Method | Sim /48 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE | Correct above 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No rotation links | 46 | 11 | 16 | 20 | 47 | .701 | .167 | .076 | 31/33 |
| Pivot | 47 | 11 | 15 | 20 | 46 | .653 | .154 | .049 | 36/36 |
| Extra rotation refinement alone | 47 | 12 | 15 | 20 | 47 | .647 | .151 | .068 | 36/36 |
| Local DEM with fixed poses | 47 | 11 | 15 | 20 | 46 | .560 | .173 | .031 | 30/30 |
| Joint, flat | 48 | 11 | 15 | 20 | 46 | .534 | .155 | .051 | 33/33 |
| Joint, reversed | 47 | 10 | 14 | 20 | 44 | .612 | .206 | .066 | 30/31 |
| Joint, local DEM | 48 | 11 | 15 | 20 | 46 | .570 | .166 | .032 | 30/30 |

With 20,000 station resamples stratified by mission, paired 95% intervals for joint minus pivot were −5.45 to +5.45 percentage points for accuracy, −0.341 to +0.073 for log loss and −0.031 to +0.066 for Brier. The pivot scores were recalibrated on the same simulated tracks as the new method, explaining the small difference in log loss from the earlier paper trail. Its station predictions reproduced exactly.

## What changed?

* Apollo 15 sweep 0 moved from the correct lunar module site to ALSEP. Sweep 4 moved from the lunar module to the correct ALSEP site. Both reversed terrain and fixed poses made those same two changes. Neither change establishes that the correct local relief drove the result.
* In an exploratory temperature swap, keeping the pivot scores and applying the joint simulation temperature gave log loss .563 versus .570 for joint at that same temperature. The lower log loss relative to the original pivot calibration is consistent with softer probabilities. No temperature was fitted on Apollo.
* In simulation, 36 of 48 sweeps had lower median relative range error with the DEM than with flat ground. Despite true simulated distances below 100 m, 1,252 of 4,344 estimates reached the 160 m limit. Distant or poorly constrained tracks can absorb pose errors. The metric depths remain unreliable.
* The local grids use 80 m sampling in simulation, 2 m on Apollo 15 and 50 m on Apollo 16 and 17. Estimated median ranges were 6.8, 9.3 and 16.9 m respectively. On Apollo 16 and 17, 67% and 59% of fitted ranges were shorter than one grid step. Interpolation gives local slope information but cannot recover missing rocks or craters. Across missions 3,153 of 9,713 estimates reached the range ceiling. Apollo has no independent range truth here.

A useful next test would compare surveyed or stereo-derived ranges to these estimates on a finer terrain grid, with independently measured camera baselines. Without that check it is hard to tell whether the limiting error is terrain sampling, the assumed pivot motion or the feature matches.

## Reproduction

Run `python checks.py`, `python study_surface.py` and `python diagnostics.py` here with NumPy and Python 3.11 or newer. Use one BLAS thread. The study verifies the frozen inputs and regenerates both CSV files and the pred archives. Each archive includes raw station scores, winning rotations and ranges indexed by training observation row. In the console sky means zero (no links). The crop script documents extraction from the existing Joshi DEM layout. The included tiles suffice for replay. Calibration uses `python study_surface.py fit` in a separate unsealed copy. The small additional diagnostics were written after the freeze.
