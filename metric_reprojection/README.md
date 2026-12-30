# Joint metric landmark matching and camera localization

**The learned reprojection model identified 43 of 52 masked Apollo panoramas, tying the skyline baseline.** With the true station supplied on held-out simulation, mean horizontal error was 33.30 m after refinement and 33.06 m at the station center. The evidence does not support using these offsets as improved camera positions.

[Protocol](plan.md) | [Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/072e17a) | [Calibration](config.json) | [All predictions](predictions.csv) | [Paired comparisons](paired.csv)

## Frozen Apollo test

All task-specific training and calibration used simulation. We reused the [masked observations](../dense_learning/README.md) from 1,184 photographs, 52 known sweeps and 31 stations. The candidate list is the known mission. These missions have been used in prior studies. The film calibration is retained. Image features and skyline proposals use the previous fiducial controls.

| Estimator | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Skyline | 10 | 12 | 21 | 43 | 1.361 | 0.273 |
| Previous descriptor with joint fit | 10 | 11 | 20 | 41 | 1.479 | 0.308 |
| New descriptor, fixed pose | 10 | 13 | 20 | 43 | 1.622 | 0.276 |
| Adjust angles only | 10 | 13 | 20 | 43 | 1.740 | 0.278 |
| Joint fit, stronger position prior | 10 | 12 | 20 | 42 | 1.633 | 0.278 |
| Joint fit, selected weaker prior | 10 | 12 | 21 | **43** | 1.445 | 0.278 |
| Permuted landmarks at selected weights | 10 | 10 | 21 | 41 | 1.411 | 0.286 |
| Remove direct skyline score | 2 | 0 | 2 | 4 | 3.451 | 0.911 |

The selected model repaired Apollo 16 group 4 (station 6 to 1) and spoiled group 5 (9 to 8), using zero-based indices. It left every other choice unchanged. The paired accuracy difference relative to skyline had a 95% percentile interval of -5.4 to +5.9 percentage points from 20,000 station-cluster resamples within missions. Mean log loss and Brier both worsened. Even the no-score arm uses skyline camera proposals and their weights in fitting. [All controls](summary.csv) include fixed-score-weight comparisons.

The Apollo offsets in the prediction file are parameters of a local fit. Station labels do not establish the camera center for each photograph. We cannot measure absolute Apollo camera errors from these labels.

## Geographic and angular errors on held-out simulation

The 48 sweeps use maps 1, 3, 5 and 7. Each has a known displaced camera center and twelve camera rotations. Conditional errors use the candidate at the true station, regardless of the chosen station. End-to-end errors use the selected station and offset, applying the local east and north displacement on a sphere of radius 1,737.4 km.

| Model | Correct /48 | Conditional mean | Conditional median | End-to-end mean | End-to-end median |
|---|---:|---:|---:|---:|---:|
| Skyline and station center | 41 | 33.06 m | 30.17 m | 1,473 m | 32.62 m |
| Translated training, fixed pose | 43 | 33.06 m | 30.17 m | 1,292 m | 32.62 m |
| Stronger prior | 43 | 33.47 m | 30.76 m | 1,056 m | 31.89 m |
| Selected weaker prior | 42 | 33.30 m | 32.23 m | 1,343 m | 32.30 m |

The selected fit reduced conditional error on 26/48 sweeps. A few wrong station choices dominate the end-to-end mean. The simulation-only control with the correct station and true angles fixed gave 33.25 m mean error. Attitude error alone therefore does not explain the failure. The median of per-sweep median absolute yaw errors on usable frames at the correct station rose from 0.61 degrees for skyline to 3.52 degrees after the selected fit. [Per-sweep errors](metric_errors.csv) and [position summary](position.csv).

## What entered the correspondence shortlist?

A post hoc diagnostic reconstructed the perturbed query surfaces and used known camera poses on odd simulation blocks. We projected the same sample of gallery landmarks into the true query camera and retained points passing the range and visibility checks. A match is correct when its 32-pixel cell contains the projection. The denominator is the subset of tested points that passed those checks. The eight proposals come from the descriptor before pose optimization.

| Horizontal range | Eligible points | Previous top 8 | Translated top 8 | Translated top 1 |
|---|---:|---:|---:|---:|
| Under 100 m | 708 | 10.5% | 17.5% | 2.0% |
| 100 m to under 1 km | 817 | 46.3% | 47.5% | 8.8% |
| At least 1 km | 2,153 | 60.4% | 59.9% | 11.1% |
| All | 3,678 | 47.6% | 49.0% | 8.8% |

For a transverse shift, image displacement scales approximately as focal length times translation divided by depth. The nearest landmarks provide strong translation leverage but the correct cell rarely survived selection. This is a plausible bottleneck. The range bins also differ in visibility, surface quality and texture. The diagnostic uses the model's own approximate visibility test on simulation and does not identify causal effects or photographic correspondence accuracy. [Counts by region](coverage.csv).

## Methods

### Training with physical translation

On even blocks 0, 2, 4 and 6 we generated 2,304 additional views of 48 sites. Each site has four random displacement bearings at radii 8, 20, 35 and 60 m, with twelve rendered directions per center. We recompute observer altitude, ray intersections, local surface shading and visibility. Lighting, camera pitch, roll, yaw and pixel noise vary. We initialized from the prior simulation-trained rendering head on frozen externally pretrained DINOv2 ViT-S/14 features.

In local east, up, north coordinates convert a gallery ray r and horizontal DEM range rho to X = rho r / norm(r_east, r_north). Project X into the translated camera. Keep points in front, inside the image and consistent with a 64 by 64 query depth grid within 12% of horizontal distance plus one metre. The reference pose and displaced views share the training surface. Independent test sweeps include terrain perturbations and occlusion. Training uses 100,248 eligible pairs per epoch, cross-entropy over the 256 query cells and a robust penalty on subpixel error of the soft expected coordinate. Ten AdamW epochs use learning rate 0.00035. The mean batch median pixel error fell from 70.4 to 52.4 at 512-pixel scale. [Training log](log.json).

### Differentiable joint pose fit

For each candidate station, frame and one of three skyline rotations, choose the nearest 15 degree gallery yaw and 64 staggered patch centers. Maximize descriptor similarity across two reference lights and compute a distribution over query cells at temperature 0.065. Keep eight candidate cells with their original softmax mass. The set is fixed during fitting. The posterior contribution of each match changes with the pose.

For a station center correction C and frame rotation R, project X using perspective division of R-transpose times (X-C). Let u be that projected pixel and v_j a candidate match. The point contributes

    log(1 + sum_j p_j exp(-||u-v_j||^2 / (2 * 20^2)) / 0.015).

The constant supplies an outlier component. Points with reference range at most 4 m or camera depth at most 1 m contribute zero. The average uses a denominator of 64. Rotations have quadratic regularization with scales 2, 1.5 and 2 degrees for yaw, pitch and roll. Position scales are 30, 4 and 30 m. We optimize one translation per panorama and station, and a separate angle correction per frame and mode, with 20 Adam iterations. Skyline mode weights are fixed during fitting. No translation is allowed between exposures in a panorama. Gallery points stay fixed and no new occlusion test is run during optimization.

Choose the position penalty by conditional mean horizontal error on the separate even-block calibration sweeps. The weaker penalty 0.012 gave 35.66 m against 35.92 m at 0.12. Calibrate the positive reprojection weight and softmax factor on panorama log loss. The selected model uses twice the skyline score plus twice the adjusted point score. Marginalize over the three modes, sum frames and divide by the square root of group size. Frames with nonpositive best skyline score contribute zero. The position penalty constrains fitting and is not directly added to the final station score. In CSV files the selected model is weak, the stronger one translated and the unmodified previous descriptor prior.

## Verification and reproduction

Run `python study.py` followed by `python audit.py` here with NumPy and Python 3.11 or later. This replays scoring from frozen pose archives, verifies input digests and labels, repeats calibration and reproduces the prior skyline baseline. [Numerical checks](checks.txt) verified camera derivatives by finite differences and identity projection within 0.00011 pixels. On a noiseless point test with known matches, joint optimization reduced 3D error from 13.93 to 1.65 m in 20 steps.

For regeneration on the original server use the prior dense training and terrain archives. From dense/ run `python ../metric_reprojection/translate.py`. In metric_reprojection/ run `python metric.py`, `python solve.py 0 2 4 6` and `python study.py fit`. Freeze before `python solve.py 1 3 5 7 15 16 17`. The equal-weight weak permutation was added for evaluation after the calibration solves and needs no separate fitting. Run checks.py here and coverage.py from dense/. The [archive manifest](archive.sha256) identifies the inputs and outputs of this run. Rebuilt files can differ across software and hardware.
