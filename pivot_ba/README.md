# Parallax in Apollo panoramas

A camera carried around a pivot sees nearby features move against the horizon. Can accounting for that motion fix the [elevation discrepancy](../adjustment/README.md) and identify more stations?

**Geometry improved. Every station prediction stayed the same.** The [protocol](plan.md), solver, simulation settings and fitted parameters were frozen at c44c331 before scoring Apollo. Earlier work on the same missions motivated the experiment. These are repeated benchmarks with known panorama membership and a mission-specific station gallery.

## Model

Let $h_i$ be the horizontal unit vector along camera i's projected optical axis. The camera center is $b h_i$ relative to a fixed pivot. A landmark with direction $u_j$ from that pivot and inverse distance $r_j$ predicts the world bearing

$$
\hat v_{ij}=\frac{u_j-b r_j h_i}{\|u_j-b r_j h_i\|}.
$$

We minimize robust chordal residuals against rotated observations, eliminating landmark updates by a Schur complement. The control fixes $b=0$. The moving model allows a single forward lever arm of 0 to 0.9 m per sweep. Only the product of radius and inverse distance enters the observation. A soft ground-plane prior centers inverse distance at $\max(0,-u_{jy}/H)$ with vertical axis y and camera height H. Median fitted radii were 0.406, 0.471 and 0.538 m for heights of 1.4, 1.6 and 1.8 m. These estimates depend on the assumed scale. Apollo provides no pivot ground truth.

We withhold one fifth of the tracks before optimization. From the first bearing of each withheld track, the ground-plane approximation and fitted camera motion predict its later bearings. Each sweep contributes one median angular error. The archived overlap graph and a broad rotation gate are shared preprocessing, so this tests prediction conditional on match selection. Near-static sensor-coordinate matches are filtered to reduce film-mark contamination.

## Simulation

We synthesized landmark tracks for the existing 96 twelve-frame sweeps with radii of 0, 0.2, 0.4 and 0.6 m, camera jitter, relief, noise and false matches. The original distant skyline observations and terrain proposals stay fixed. This simulation changes feature geometry without rendering new pixels or modeling occlusions. Four even-numbered terrain blocks selected the inverse-range prior width (0.02 per metre) and score temperatures. Four odd blocks supplied 48 test sweeps.

| Median across test sweeps | Rotation only | Pivot |
|---|---:|---:|
| Relative rotation error | 1.108° | 0.255° |
| Withheld bearing error | 0.251° | 0.169° |
| Correct station count | 47/48 | 47/48 |

Median absolute radius error was 0.014 m. In a separate exact-zero control with camera jitter disabled, the largest fitted radius was below 0.010 m.

## Frozen evaluation

The 1,184 frames cover 31 stations. We used 70,624 training tracks and withheld 17,684. The table reports median sweep errors and correct station counts.

| Apollo | Rotation only | Pivot | Improved sweeps | Correct with either fit | Without rotation links |
|---|---:|---:|---:|---:|---:|
| 15 | 0.392° | 0.215° | 13/14 | 11/14 | 11/14 |
| 16 | 0.337° | 0.244° | 13/16 | 15/16 | 16/16 |
| 17 | 0.438° | 0.396° | 17/22 | 20/22 | 20/22 |
| All | 0.376° | 0.282° | 43/52 | 46/52 | 47/52 |

The median paired reduction was 0.073° (95% percentile interval 0.049–0.091° from 20,000 station resamples within missions). Restricting the analysis after evaluation to the 38 sweeps with fully connected training graphs gave 31 improvements and a median reduction of 0.082°.

As a diagnostic we aligned the largest connected component of each reconstructed skyline to the true station's DEM profile. These components include 1,160 frames. Median absolute elevation bias fell from 9.67° to 3.12° and decreased in 51 sweeps. This comparison uses the correct site and a fitted azimuth. It cannot establish absolute attitude accuracy.

For retrieval, adjacent rotations supported by at least four training tracks constrain the existing terrain search. Landmark depths never enter the DEM score. The terrain search can still adjust poses. Thus this test measures how useful the rotations are to that particular solver.

| Method | Log loss | Brier | Expected calibration error | Correct above 90% |
|---|---:|---:|---:|---:|
| Rotation only | 0.689 | 0.159 | 0.033 | 37/38 |
| Pivot | 0.647 | 0.154 | 0.049 | 36/36 |
| No rotation links | 0.701 | 0.167 | 0.076 | 31/33 |

Paired 95% station intervals for pivot minus rotation include zero for log loss (−0.134 to +0.013) and Brier score (−0.018 to +0.006). The evidence for better confidence is inconclusive.

## Reproduction

From this directory run `python check.py`, `python infer.py`, then `python summary.py`. The first two verify the frozen files. The track archives store camera and track indices followed by unit rays. The extractor documents the scan preprocessing for the original Linux data layout. The archives suffice to reproduce both evaluations without downloading photographs. In the CSV files, full denotes the pivot fit, pure denotes rotation only, and zero denotes the search without rotation links. The mae columns contain median absolute profile residuals.
