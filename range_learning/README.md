# Range-aware learning of lunar landmarks

**The full model identified 41 of 52 masked Apollo panoramas, two fewer than the skyline baseline.** Weighting nearby points helped shortlist recall on simulated terrain. Adding a pose information objective gave up part of that gain. Neither change established a camera position improvement.

[Protocol](plan.md) | [Weights and calibration freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/c1838ef) | [Terrain reader fix](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/43ecb43) | [Predictions](predictions.csv) | [Summary](summary.csv) | [Paired changes](paired.csv)

## Apollo 15, 16 and 17

Each known panorama is classified within its mission. All variants use the earlier [masked photograph features and skyline poses](../dense_learning/README.md). The test covers 1,184 images in 52 groups at 31 candidate stations. The missions have appeared in previous studies. We trained and calibrated on simulation alone, then froze the comparison. The first Apollo terrain load failed because the imported reader needed the mission identifier. We added that assignment and updated the file digest before any held-out scores were computed. We kept all trained heads, scales and analysis rules fixed.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Skyline only | 10 | 12 | 21 | 43 | 1.361 | 0.273 |
| Previous translated head on new maps | 10 | 9 | 20 | 39 | 1.521 | 0.316 |
| Equal training weights | 10 | 12 | 21 | 43 | 1.392 | 0.279 |
| Range weights | 10 | 12 | 21 | 43 | 1.380 | 0.279 |
| Range and information weights | 10 | 12 | 20 | 42 | 1.379 | 0.276 |
| Full model with predicted range check | 10 | 11 | 20 | 41 | 1.424 | 0.284 |

The full model introduced errors in Apollo 16 group 5 (station 9 to 8) and Apollo 17 group 0 (9 to 10), with no corrections over skyline. Indices start at zero. Its accuracy difference was -3.8 percentage points, with a 95% percentile interval from -8.9 to 0 points based on 20,000 station-cluster resamples within missions. Against the earlier translated head on the new maps, the full model won twice and lost no decisions. The earlier head scored 43/52 in its [original map experiment](../metric_reprojection/README.md).

The main rows have independently simulation-calibrated weights. Holding the full model's score scale fixed, the information-trained head without the range check scored 42/52 on the new maps and 40/52 on the previous gallery. Permuting matches, or dropping all points within 100 m, also yielded 42/52. The new map comparison changes the rendering and sampling as well as local terrain resolution. No real camera position accuracy follows from these station labels.

## Independent high-resolution simulation

There are six held-out NAC regions with four sites each and two twelve-frame sweeps per site, one at 8 m and one at 30 m displacement. The observation and reference surfaces have independent elevation perturbations. To measure local pose recovery, give the solver the station and initialize rotations with independent errors of standard deviations 3, 2 and 2 degrees in yaw, pitch and roll. Correspondence recall is a separate diagnostic using true poses and a visibility check.

| Descriptor | Under 100 m, top 1 | Under 100 m, top 8 | 100 m and farther, top 8 |
|---|---:|---:|---:|
| Previous translated | 4.47% | 28.52% | 78.52% |
| Equal weights | 4.59% | 30.47% | 72.66% |
| Range weights | 4.76% | **31.49%** | 70.77% |
| Range plus information | 4.56% | 29.96% | 70.26% |

These pooled counts include 3,531 eligible near points and 3,329 farther points. The gain for range weighting over the previous head occurred in four of six regions. Against equal-weight retraining the gain was 1.02 points. All newly trained heads lost distant recall. The earlier study's 17.5% near recall used different sites, a coarser map, and a sparser diagnostic sample. The previous descriptor was rerun here to provide a matched comparison. [Match counts](matches.csv)

### What the depth estimate captures

The information-trained model predicted log horizontal range on each image ray. For 100,941 simulated ground rays within 100 m, mean absolute error was 3.19 m. About 76% of those rays hit within 10 m. A post hoc reference predictor uses the training median below 100 m for each image row. Neither calculation counts sky or tests range against real photographs.

| True range | Rays | Predicted range MAE | Row median MAE |
|---|---:|---:|---:|
| Below 10 m | 76,835 | 0.85 m | 1.27 m |
| 10 to 30 m | 17,026 | 5.60 m | 7.34 m |
| 30 to 100 m | 7,080 | 22.73 m | 43.48 m |

The pooled average understates error at longer ranges. These are correlated rays on gridded synthetic terrain. A cell spacing of several metres limits the physical detail of very close surfaces. [Distance diagnostic](distance.csv)

### Camera position

| Model | 8 m starts | 30 m starts | Local mean | Regional mean |
|---|---:|---:|---:|---:|
| Station center | 8.00 m | 30.00 m | 19.00 m | 33.06 m |
| Previous head | 8.09 m | 29.82 m | 18.96 m | 33.30 m |
| Equal weights | 8.02 m | 29.82 m | 18.92 m | 34.61 m |
| Range weights | 8.29 m | 29.86 m | 19.08 m | 33.70 m |
| Range plus information | 8.34 m | 29.99 m | 19.16 m | 34.35 m |
| Full model | 8.34 m | 29.46 m | 18.90 m | 33.94 m |

The full model improved 24/48 local positions. The mean error change versus the center was -0.10 m with a region-resampled 95% interval from -1.17 to +0.76 m. The regional column uses a separate 48 sweeps, existing regional maps and skyline initialization. It conditions on the true station. Full model station recognition there was 41/48, equal to skyline. [Position errors](errors.csv) and [individual groups](position.csv).

## Method

### Map and query reconstruction

At each candidate we cast rays into a terrain grid, including lunar curvature, and interpolate the first range crossing for each azimuth and elevation. A 1,440 by 1,051 angular table supplies surface points and visibility. The gallery uses 24 headings and two Sun directions with a 49 degree field of view. In the Apollo study we use NAC stereo grids of 2, 2 and 5 m spacing respectively out to 800 m, then the 50 m regional terrain out to 45 km. Missing NAC pixels use regional infill. One Apollo 15 window has only 61% native coverage. Synthetic NAC windows end at 800 m. We also learn a single-view range image from simulated targets. This does not produce a surveyed 3D map from Apollo photographs.

### Training and information objective

Use sites 1, 4, 7 and 10 in each of neighborhood blocks 0, 1, 3, 5, 7 and 9. The held-out blocks are 2, 4, 6, 8, 10 and 11. These identifiers are separate from the older regional simulation split. Each training epoch sees 576 query images, 5,449 eligible point matches and 2,475 matches within 100 m. The frozen DINOv2 backbone has external pretraining. Each new head starts from the simulation-trained translated descriptor, then learns matching, a correction within the selected 32-pixel cell, and normalized log range through 800 m. All three use the same seed, batches and 14 epochs. We use a single training seed.

Range weighting multiplies each visible correspondence loss by 1 + 3 / (1 + (r/100)^2), normalized over the batch. For each landmark let J be the perspective reprojection Jacobian with east, north, height and local rotation columns, scaled by 10 m, 10 m, 2 m and 2 degrees per rotation and divided by 32 pixels. Define q as the predicted probability of the true cell times a Gaussian penalty for subcell error with 16 pixel scale. For each view compute

    H = I + sum_i q_i J_i^T J_i
    information = log det H - log det H[nuisance,nuisance].

The difference is the log determinant of the horizontal Schur complement after accounting for height and rotation uncertainty. Subtract 0.3 times its batch mean from the range-weighted matching and depth loss. This is a differentiable training surrogate using known simulated geometry. It does not guarantee calibrated measurement covariance. The analytic Jacobian agreed with automatic differentiation to within 0.000001. [Checks](checks.txt) and [training trace](training.json).

### Inference

The [previous joint solver](../metric_reprojection/README.md) fits a shared translation and per-frame rotations for each candidate station. The new heads correct each of the top eight cell centers by up to 16 pixels per axis. For a map landmark originally within 100 m, the full model multiplies its match probabilities by 0.2 + 0.8 / (1 + (delta/0.65)^2), where delta is the difference between predicted and reprojected log(1 + range). This factor varies with camera translation. The penalty on normalized translation is 0.012. Fit positive score coefficients and temperature by station log loss on the even regional simulation blocks. The four odd regional blocks and Apollo are excluded. The regional calibration gallery is coarser than the new Apollo maps.

## Reproduction

Run `python study.py` and `python audit.py` here with NumPy and Python 3.11 or later. They replay the released score archives, check calibration, frame order and archived digests, reproduce the previous skyline decisions and generate the tables. The key reconstruct is the full model, info omits predicted range gating and same_ denotes identical score weights. The distance diagnostic is exploratory.

Full generation uses the original Joshi archives and prior experiments. With one CUDA GPU, from dense/ run `python ../range_learning/surface.py 0 1 3 5 7 9`. From range_learning/ run `python learn.py`, `python infer.py fit` and `python study.py fit`. Freeze before running surface.py from dense/ on 2 4 6 8 10 11 15 16 17. Then run `python infer.py test`, `python checks.py` and `python distance.py` from range_learning/. Fresh runs can have different byte hashes. [Archive manifest](archive.sha256).
