# Elevation bias and joint adjustment of lunar panoramas

**The source of the rotation measurements matters.** When the same image pairs were registered using upper-half features, all 28 eligible sweeps had smaller absolute elevation bias than with lower-half features. The median paired reduction was 4.86°. A pivoting camera reproduced the direction of the effect in a controlled calculation.

**Lower bias did not improve retrieval over the matched control.** Joint adjustment identified 46 of 52 Apollo panoramas. Allowing the same position search without linking rotations identified 47. The stronger evidence favors searching over station offsets when scoring photographs.

[Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/1b5fd28) · [Plan](plan.md) · [Parameters](config.json) · [Matched sweeps](matched.csv) · [Apollo decisions](apollo.csv)

![Absolute elevation bias for matched upper and lower image feature sets](height.svg)

## Where the elevation discrepancy comes from

The [earlier reconstruction](../spectral/README.md) estimated relative camera rotations from SIFT matches, then fitted the vertical axis of each sweep from the observed rays. It measured median signed elevation residuals of +10.03°, +9.42° and +5.75° on Apollo 15, 16 and 17. The residual is the difference between the observed and true-site map profiles at supported bearings after spectral yaw alignment. Even comparing profile medians without estimating yaw gives +11.18°, +9.90° and +5.80°. A yaw error alone cannot account for this pattern. The corresponding median aligned residual in held-out textured simulation was +0.54°.

We refit rotations using feature pairs in the upper half of both images and again using the lower half. These bands are proxies for scene distance. They contain no measured depths. We used the same images, focal lengths, detector output, vertical-axis fit and station DEM. In the stricter comparison below, each arm retained exactly the same camera pairs and assigned them identical weights. We required a connected component covering at least 75% of the sweep in each arm.

| Mission | Common feature links | Eligible sweeps | Upper-half signed bias | Lower-half signed bias |
|---|---:|---:|---:|---:|
| Apollo 15 | 313 | 7/14 | +4.79° | +10.63° |
| Apollo 16 | 411 | 5/16 | +3.03° | +9.01° |
| Apollo 17 | 834 | 16/22 | +1.02° | +6.58° |

The upper-half fit had smaller absolute bias in all 28 eligible sweeps. This result is conditional on connectivity. The remaining 24 sweeps are included in retrieval. Before any horizon or vertical-axis fit, the median paired difference in the apparent rotation axis tilt (upper minus lower) was −5.74°, −5.01° and −2.87°. The discrepancy is already present in relative registration. The pairwise axis is a diagnostic, not a measurement of gravity.

### Camera pivot control

In an ideal pinhole calculation, rotate a camera pitched down 12° through 15° of yaw, 1.6 m above flat ground. For each trial, displace its optical center by rotating it around a vertical pivot at a fixed horizontal radius. Intersect rays with ground or distant landmarks, reproject into the second image, and fit a pure rotation separately in each image half.

| Pivot radius | Upper apparent axis tilt | Lower apparent axis tilt |
|---|---:|---:|
| 0 m | −12.00° | −12.00° |
| 0.2 m | −10.83° | −8.95° |
| 0.4 m | −9.68° | −5.98° |
| 0.6 m | −8.53° | −3.08° |

A displaced optical center creates the observed direction of error even with exact correspondences. This supports foreground parallax as a mechanism. We did not estimate actual pivot radii or separately identify distortion, scan warping, changing posture or feature mismatches. Upper-half matching alone leaves residual bias and loses connections.

## Frozen Apollo results

One decision per known panorama, using all 1,184 photographs. The diagnostic study examined these same missions before retrieval. It motivated the upper-half arm. All numerical fitting and penalty selection used simulated data. These are reused benchmarks, not unseen missions.

| Method | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Center, no links | 10 | 13 | 20 | 43 | 0.719 | 0.251 | 0.131 |
| Position search, no links | 11 | 16 | 20 | 47 | 0.701 | 0.167 | 0.076 |
| Center, upper links | 10 | 13 | 20 | 43 | 0.870 | 0.241 | 0.129 |
| Position search, all links | 11 | 15 | 20 | 46 | 0.648 | 0.150 | 0.070 |
| Position search, lower links | 12 | 15 | 20 | 47 | 0.654 | 0.162 | 0.053 |
| Joint, upper links | 11 | 15 | 20 | 46 | 0.672 | 0.149 | 0.068 |
| Previous dense pooling | 11 | 14 | 21 | 46 | 0.782 | 0.199 | 0.081 |
| Equal logit blend of joint and pooling | 12 | 15 | 20 | 47 | 0.646 | 0.145 | 0.041 |

The primary joint comparison against position search without links gained no correct decisions and lost one. The difference was −1.92 percentage points (95% interval −6.00 to 0.00). The log loss difference was −0.029 (−0.115 to +0.060) and Brier difference −0.018 (−0.049 to +0.016). The joint model made 37 decisions above 90% confidence and got 36 right. The no-link control got 31 of 33 right.

Compared with keeping the observer at the center while using upper links, position search corrected three errors and lost none. The log loss difference was −0.198 (−0.419 to −0.017). Intervals use 20,000 station resamples within missions and are conditional on this benchmark. Secondary contrasts are exploratory. Tests on all links and lower links have different numbers of usable constraints. The matched-pair diagnostic above addresses this distinction for elevation bias only.

### Negative control for residuals

After fitting against each candidate terrain map, median absolute elevation residuals at the true station were 0.064°, 0.062° and 0.059° on Apollo 15, 16 and 17. For the median wrong station they were 0.118°, 0.079° and 0.146°. These are in-sample ray residuals. They cannot validate absolute attitude or be compared as direct accuracy improvements over the map-independent panorama elevations. Incorrect stations can also explain large portions of a smooth skyline.

## Joint objective

Use one station and one shared observer offset for the entire sweep. For each proposed yaw the [terrain solver](../TerrainPose/solver.cpp) fits pitch and roll and projects the observed horizon rays to the corresponding DEM bearings. A change in attitude changes the correspondences. We use the original 96-column skyline score with attitude priors. It rewards both small angular residuals and agreement in shape over four detector columns.

For camera-to-world row rotations $R_i$, a relative rotation $L_{i,i+1}$ maps ray $i$ to its partner in the next camera. Define $d_i=\tfrac12\lVert R_i-L_{i,i+1}R_{i+1}\rVert_F^2$. For every candidate station $s$ and offset $j$ we maximize

$$
\log\pi_j + \sum_i U_i(s,j,R_i) -
\lambda\sum_{i\sim i+1}\frac{d_i}{d_i+2-2\cos\delta}.
$$

* The offset prior has mass 0.5 at the station and 0.125 at each cardinal offset 60 m away. We search these five discrete positions and keep the best score. The model does not estimate a separate translation per photograph or the pivot radius.
* We retain the best 24 of 720 yaw proposals plus a winner from each 15° sector. These lists may overlap. The chain uses available direct links between consecutive frames only. Photographs below 0.1 mean horizon confidence have zero unary evidence and no links. The primary arm uses matches above the principal point in both images.
* Dynamic programming solves the finite chain exactly. Two further passes allow each pose to stay put or move one Euler angle in either direction by 0.25° and then 0.125°. Both passes recompute the projected correspondences, the terrain score and relative rotation penalties. This procedure is approximate for the continuous problem. It does not guarantee a global optimum over unrestricted rotations.
* The shared position and orientation tracks are selected before station softmax. We divide scores by the square root of sweep length. The upper-half rotation penalty and angular width were selected from a 3 × 3 grid by regularized station log loss on simulation before local refinement. The selected values were 4 and 10°, the latter at the grid boundary. We fitted a scalar inverse temperature for each variant after refinement.

## Simulation and validation

Calibration used 48 twelve-view sweeps from the four even [textured simulation blocks](../spectral/README.md). Evaluation used the four odd blocks. The simulations have a fixed optical center within a sweep. The separate pivot experiment tests a physical effect missing from these calibration scenes. The joint estimator and the same position search without links both identified 46/48 stations. Their log losses were 0.085 and 0.198. The all-feature and lower-half variants each recovered 47/48.

Given the correct simulated station, selecting a discrete offset increased horizontal RMSE from 37.64 m at the nominal center to 41.20 m. The discrete offset can absorb map and attitude errors. It should not be interpreted as an independently validated position estimate.

## Reproduction

Run the following from this folder with Python 3.11+ and NumPy.

~~~sh
python bias.py
python pivot.py
python height_chart.py
python verify_adjustment.py
python experiment.py
python residuals.py
~~~

The numerical tests compare max-sum inference with exhaustive enumeration on small chains, check camera rotation conventions and compare projected scores with archived C++ proposals. The [decision table](apollo.csv) uses zero-based station indices from each map and the original group order. Diagnostic fields refer to the true-site fit. Offset indices are center, north, east, south and west. The reported median absolute error is an angular residual in degrees.

To repeat fitting, use a separate sibling copy without freeze.sha256 and run `python experiment.py fit`. For fresh proposal generation use Linux, NumPy, SciPy, OpenCV, the [dense inputs and solver](../dense/README.md), [offset banks](../probabilistic_dem/README.md) and [spectral assets](../spectral/README.md). Place strata.py, upper_sim.py and propose.py alongside measure.py, sweep_links.py, texture.py, pan_sim.py and ms_collect.py in a scratch dense/ folder. Supply the texture archives, prior ms15–17 archives and original image sources. Run strata.py for the diagnostic Apollo links and upper_sim.py for simulation links. Run propose.py with the eight simulation block numbers before fitting and with 15 16 17 only after the freeze. Copy the resulting strata and proposal archives to the scratch study directory. Stored proposals use 0.002 units for score, pitch and roll, and 0.5° for yaw.

The manifest pins the adjustment code, parameters, simulation proposals, diagnostic links and selected inherited dependencies. It excludes external scans, rasters and compiled binaries. The Apollo proposal archives, residual checks, chart and decision table were added after freezing.
