# Can persistent photographic landmarks identify lunar terrain?

**The added terrain relief left every masked pivot decision unchanged and cost the robust bundle one correct panorama.** We recovered 1,844 candidate landmarks from masked Apollo feature tracks. A simple ground-plane calculation predicted later observations more often than free triangulation. These findings favor the existing robust bundle for station recognition.

[Protocol](plan.md) | [Frozen model](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/2747ace) | [Station decisions](predictions.csv) | [Summary](summary.csv) | [Paired intervals](paired.csv) | [Local points](local_points.csv)

## Frozen station test

Each of 52 known panoramas from 1,184 photographs competes against the station list for its own mission. There are 31 stations. Previous studies used these missions. The primary method processes each panorama independently. The archived robust bundle also has access to links across panoramas. We report log loss in bits throughout, including for previously published controls whose original tables used natural logarithms.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Pivot or flat relief | 11 | 15 | 20 | 46 | .993 | .197 |
| Persistent relative relief | 11 | 15 | 20 | 46 | 1.037 | .201 |
| Reversed terrain | 11 | 13 | 20 | 44 | 1.071 | .218 |
| Two-view tracks | 11 | 15 | 20 | 46 | .967 | .194 |
| Uniform weights | 11 | 12 | 20 | 43 | 1.373 | .250 |
| Absolute elevation | 12 | 10 | 20 | 42 | 1.466 | .272 |
| Robust bundle | 11 | 16 | 21 | 48 | .824 | .125 |
| Bundle plus persistent relief | 11 | 15 | 21 | 47 | .848 | .138 |

The added relief changed scores in every panorama. Mean loss increased by 0.044 bits over pivot. A paired station bootstrap within missions gave a 95% percentile interval of -0.027 to +0.122 bits over 20,000 draws. The bundle comparison lost Apollo 16 group 2. Shared images and cross-panorama links can induce dependencies across stations.

## Which structures survived?

The [masked input archive](../marginal/measure_pose.py) supplies image keypoints matched across overlapping film frames. It uses inpainting and excludes keypoint centers near fiducials while retaining film calibration. We reused those correspondences and recomputed camera poses, triangulation and terrain scores. Persistence here means a track within one panorama, with no claim about recognition across missions or lighting conditions. Scene features may include equipment, rocks and other objects absent from the map.

| Mission | Reserved tracks | At least three views | Connected for prediction | Passed full geometry checks |
|---|---:|---:|---:|---:|
| 15 | 3,631 | 486 | 485 | 371 |
| 16 | 4,626 | 767 | 767 | 552 |
| 17 | 9,072 | 2,152 | 2,152 | 921 |
| Total | 17,329 | 3,405 | 3,404 | 1,844 |

The [point export](local_points.csv) gives anchor-ray reconstructions in separate local coordinate systems with vertical axis up and arbitrary horizontal orientation. Disconnected camera components can have different orientations. Estimated metric scale depends on the camera pivot and height prior. These points have no surveyed Apollo depth labels. [Support by panorama](support.csv) and [track-level depths](depth.csv).

## Predicting the last observation

Triangulate using earlier observations, then project to the final camera. Count ray chord errors below 0.015 (about 0.86 degrees) on all connected tracks with three or more observations, before the final geometry filters. A negative initial range counts as a failure (sentinel 1). The observations are held out of camera fitting, but feature association already used the full tracks. This measures consistency conditional on matching. The images and camera estimates are shared across tracks.

| Predictor | Apollo 15 /485 | Apollo 16 /767 | Apollo 17 /2,152 | Total /3,404 |
|---|---:|---:|---:|---:|
| Rotate first bearing | 90 | 242 | 990 | 1,322 |
| Mean earlier bearing | 141 | 306 | 1,146 | 1,593 |
| Triangulate earlier rays | 375 | 582 | 990 | 1,947 |
| Intersect first bearing with ground plane | 421 | 708 | 1,700 | 2,829 |

The [mean and ground-plane comparisons](controls.csv) are post-freeze diagnostics. The ground calculation uses a plane 1.6 m below the pivot and infinite range for upward rays. It beat triangulation on 46 panoramas, tied on five and lost on one. Camera fitting already uses a soft ground prior on separate tracks. The result supports strong range regularization for these short baselines. It does not establish the physical flatness of the scene. Neither diagnostic changed station scoring.

## Training and registration

The earlier [multi-baseline study](../multibase/README.md) also triangulated landmarks. Here one fifth of tracks by seeded permutation are reserved before fitting rotations and an effective pivot radius. The remaining tracks supply the [camera solution](../pivot_ba/bundle.py). The reserved rays determine ranges by least squares perpendicular to the viewing directions, before any local DEM comparison. Require a connected camera component, range 1 to 100 m, RMS ray error below 0.02 and transverse leverage above 0.005 m. Persistent tracks must have at least three observations and pass the final-view check. The final observation then participates in the full range estimate.

A regularized logistic model learns the probability of relative depth error below 25% from angular residuals, leverage, span, range, track length and prediction errors. We trained on 1,453 eligible simulated tracks from blocks 0 and 2. Blocks 4 and 6 selected score weight 32 by station log loss on 24 panoramas. The existing pivot scale was calibrated on even simulation blocks. The simulator projects landmarks onto perturbed synthetic relief with noise, outliers and dropout. It does not reproduce feature detection or occlusion in Apollo photographs.

For each candidate and five observer offsets, use the skyline-constrained anchor attitude and estimated range to locate points. Compare pairwise height differences to map relief at their horizontal coordinates, skipping separations below one map cell. For observed difference d, terrain difference h and propagated scale s, the contribution is

    reliability_i * reliability_j * (K((d-h)/s) - K(d/s)),  K(x) = 1/(1+x^2).

Sample up to 4,096 pairs per panorama. Divide the sum by the sampled pair count plus six. Marginalize this score over the existing pivot offset probabilities. Flat terrain makes the difference exactly zero. The reversed control reflects both horizontal coordinates about each offset. The secondary bundle test adds the same station score change to archived bundle logits, without retraining or assuming those signals are independent in reality.

On held-out simulation blocks 1, 3, 5 and 7, pivot and full identified 47/48 each (0.0864 and 0.0859 bits). Only 16/48 had active relief evidence. The model predicted 45.5% reliable depths across 2,843 eligible tracks, while 34.5% were within tolerance. The apparent simulation improvement was small and did not transfer.

## Replay

Run `python replay.py` here with Python 3.11+ and NumPy 2. The script checks the freeze, regenerates all clouds from archived observations, checks scores against the release and masked pivot baseline, refits the simulation model for verification, and runs the additional diagnostics. The local cloud caches are regenerated and ignored by Git. [Raw scores](scores.npz), [reserved track estimates](landmarks.npz), [calibration](config.json) and [frozen inputs](freeze.sha256).
