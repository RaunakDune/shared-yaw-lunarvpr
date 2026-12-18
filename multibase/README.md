# Resolution and baseline in lunar station recognition

**The full model identified 47 of 52 Apollo panoramas. The wider matches changed no station predictions.** The one correction relative to the pivot model also occurred with the local terrain reversed. The data do not establish a gain from higher map resolution or wider camera spacing.

[Pre-evaluation commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/ec78ca3) · [Protocol](plan.md) · [Terrain sources and hashes](sources.md) · [Calibration](config.json) · [Apollo decisions](apollo.csv) · [Pair audit inputs](apollo_pairs.csv) · [Simulation](simulation.csv)

## Frozen test

We used 1,184 photographs in 52 known panoramas at 31 previously studied stations. Each camera sequence competes against the stations of its own mission. A separate sweep may be used as an unlabeled partner in the full method. The within-sweep arm never needs a partner. The initial distant skyline search and its camera estimates use the same maps across all local resolution tests. Only the nearby surface is changed.

| Model | Sim /48 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No rotation links | 46 | 11 | 16 | 20 | 47 | .701 | .167 | .076 |
| Pivot | 47 | 11 | 15 | 20 | 46 | .653 | .154 | .049 |
| First two views per track | 47 | 12 | 15 | 20 | 47 | .655 | .153 | .080 |
| All within-sweep views | 47 | 12 | 15 | 20 | 47 | .654 | .153 | .080 |
| 50 m with 50 m weights | 47 | 11 | 15 | 20 | 46 | .652 | .154 | .049 |
| 50 m with native weights | 47 | 12 | 15 | 20 | 47 | .651 | .156 | .065 |
| Without resolution and parallax weights | 47 | 12 | 15 | 20 | 47 | .655 | .154 | .068 |
| Reversed local relief | 47 | 12 | 15 | 20 | 47 | .666 | .162 | .077 |
| Native NAC, all baselines | 47 | 12 | 15 | 20 | 47 | .651 | .153 | .080 |

Log loss, Brier score and ten-bin calibration error are for Apollo. The full method changed Apollo 15 sweep 4 from the lunar module to the correct ALSEP station. No wider pair passed there. Reversing terrain, using just the first two views or replacing native relief with a 50 m version at fixed weights all produced the same top decisions. Confidence above 90% was correct on 35/36 sweeps, versus 36/36 for pivot. Simulation temperatures were fitted separately for each model. The paired 95% station bootstrap intervals for full minus pivot were 0 to +5.66 percentage points for accuracy, −0.030 to +0.025 for log loss and −0.017 to +0.013 for Brier (20,000 resamples within missions). One changed decision provides little evidence. Cross-sweep dependencies can also violate independence between sampled stations.

## Geometry

The [pivot solver](../pivot_ba/README.md) estimates camera orientations and a horizontal lever arm with a 1.6 m eye-height prior. In the local sweep frame let $C_i$ be the resulting camera centers and $d_i$ the rotated unit bearings for one feature. Before consulting any candidate terrain we intersect the rays by solving

$$
\bigg[\sum_i (I-d_i d_i^T)\bigg]P=\sum_i (I-d_i d_i^T) C_i.
$$

We center at the mean camera location and damp the solve by $10^{-10}I$. The signed first-ray range is $r$. Effective transverse baseline $B$ is the root sum of squared camera departures from their mean projected perpendicular to the rays. The system uses 1–100 m ranges, RMS chord residual below 0.02 and $B>0.005$ m. It projects each range along its anchor ray under each candidate pose from the existing skyline solver. This stage reranks station and observer offsets with those rotations fixed. It does not perform a second pose optimization.

For map step $s$, the resolution and triangulation weight is

$$
w=\frac{1}{1+(s/r)^2}\frac{1}{1+(0.004r/B)^2}.
$$

We multiply by a robust angular weight and a signed bounded similarity to the local surface. The height scale includes an inverse parallax term proportional to $r^2/B$. These are heuristic reliability weights. A small angular residual cannot by itself establish metric scale. Local maps use the original NAC samples at 2 m on Apollo 15 and 16 and 5 m on Apollo 17. Coarsening averages roughly 50 m windows on a 50 m lattice. The resolution control holds the weight formula at native spacing while changing only the elevations used by the local score.

Of 70,624 Apollo training tracks, 14,567 had three or more observations. In total 56,068 passed geometric screening. Median within-sweep camera separation (median of sweep medians of maximum track spans) was only 0.192 m. The camera centers come from the pivot model. There are no surveyed baselines in the test.

## Separate photographs and the scale failure

Within a mission we propose pairs from different panoramas using visual words and reciprocal RootSIFT matches. No station identity is consulted. We fit rotation plus horizontal translation with inverse ranges predicted by a horizontal ground plane. At least eight training inliers and four finite nearby points are required. A quarter of the matches screen the fit against pure rotation. Their median error must be below 0.015 in unit-ray distance and at least 20% smaller. The accepted span must lie between 0.4 and 12 m. We triangulate the training inliers and assign 25% of local evidence to accepted wider tracks when usable. Otherwise the within-sweep score is retained.

| Mission | Directional attempts | Accepted | Same labeled station | Sweeps receiving extra evidence |
|---|---:|---:|---:|---:|
| 15 | 118 | 0 | 0 | 0 |
| 16 | 92 | 1 | 1 | 1 |
| 17 | 422 | 25 | 4 | 6 |

The 632 attempts are both directions of 316 image pairs. The 26 accepted directions supplied 861 usable point estimates over seven sweeps. After evaluation, the station audit found 21 accepted directions between different stations, all on Apollo 17. Those station centers were 196–3,978 m apart (median 1,232 m). Estimated baselines were 0.45–9.92 m (median 1.10 m). Ten of these directions went from ALSEP to station 1. Correspondences can describe shared distant terrain, repeated features or spurious matches. The held-out angular test cannot distinguish these explanations. Even same-station labels do not validate distance. The current cross-sweep gate is unsuitable for metric localization.

## Simulation

Four even blocks supplied 48 calibration sweeps. The best positive terrain multiplier, 0.5, gave calibration log loss .2063 versus .2015 for pivot. Pivot remains the preferred model by this rule. We froze the positive-weight challenger and controls before four odd blocks and Apollo. Held-out simulation log loss was .0604 for the challenger and .0558 for pivot.

The test augments the earlier 80 m surfaces with procedural fine relief shared between reference and query, with phase perturbations and query noise. The skyline images are inherited. Features are projected separately without occlusion modeling. Among 661 tracks with three or more views usable under both estimators across 23 eligible sweeps, median sweep relative range error fell from 34.9% to 32.8%. Sixteen sweeps improved. This is conditional on usable geometry.

With extra synthetic camera positions at 0, 1, 3 and 5 m, respectively 0, 9, 4 and 1 of twelve assigned trials passed. One 3 m and one 5 m trial lacked fourteen matches. The only accepted 5 m trial estimated 2.93 m. Synthetic partners came from the same scene and did not simulate the cross-station confusions seen in the archive.

## Reproduction

From this directory use Python 3.11 or newer with NumPy and one BLAS thread. Run `python checks.py`, `python experiment.py`, then `python audit.py`. The experiment verifies frozen files before scoring. In console output sky denotes the no-link control. Archives contain raw scores, and CSVs include the calibrated confidence and decisions. The audit verifies every decision, reproduces earlier pivot predictions and compares the accepted pair scales with station coordinates. To repeat simulation calibration, use `python experiment.py fit` in a separate copy without the freeze file. The audit was added after scoring. No Apollo results were used to change the frozen solver.
