# Camera position uncertainty and terrain scale

**The full model recovered 521 of 1,184 Apollo photographs (44.00%), up from 509 (42.99%).** The Brier score improved on all three missions. The gain in first-place matches came from Apollo 17 and remains uncertain across stations. On held-out simulations the model lost 16 correct matches. The experiment supports taking camera displacement into account when estimating station probabilities. It gives little evidence for our specific rule for weighting terrain pixels.

![Paired changes in station recall and 95% intervals](comparison.svg)

## Frozen results

Counts are photographs whose first match was the correct station. There were nine candidate stations on Apollo 15 and eleven each on Apollo 16 and 17. We counted tied maxima and weak skyline abstentions as misses, including 19, 11 and 45 abstentions respectively. The reference is the unclipped single-pose, best-light model from the [joint study](../joint/README.md). It differs by one hit in opposite directions on Apollo 16 and 17 from the older clipped model.

| Model | Sim /288 | A15 /261 | A16 /348 | A17 /575 | Apollo /1,184 | Apollo log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Skyline | 129 | 113 | 93 | 299 | 505 | 1.6998 | 0.6724 | 0.0361 |
| Skyline with position uncertainty | 132 | 116 | 93 | 307 | 516 | 1.6717 | 0.6571 | 0.0404 |
| Native dense baseline | 143 | 126 | 85 | 298 | 509 | 1.6936 | 0.6726 | 0.0461 |
| Smoothed only | 138 | 113 | 88 | 298 | 499 | 1.6967 | 0.6696 | 0.0616 |
| Two scales at center | 135 | 124 | 83 | 302 | 509 | 1.6772 | 0.6645 | 0.0607 |
| Native with position uncertainty | 135 | 126 | 86 | 303 | 515 | 1.6552 | 0.6522 | 0.0489 |
| Full without scale averaging | 132 | 127 | 79 | 308 | 514 | 1.6569 | 0.6524 | 0.0597 |
| Full without position uncertainty | 130 | 124 | 80 | 296 | 500 | 1.6830 | 0.6663 | 0.0574 |
| Full with uniform pixel weights | 134 | 130 | 81 | 316 | 527 | 1.6478 | 0.6475 | 0.0568 |
| Full | 127 | 123 | 84 | 314 | 521 | 1.6470 | 0.6486 | 0.0513 |

The full model corrected 76 baseline errors and introduced 64. It gained 16 on Apollo 17, lost three on Apollo 15 and lost one on Apollo 16. The Apollo 17 Lunar Module station contributed nine net gains (33 to 42 of 80). Averaging recall equally across the 31 stations gives 42.15% for the baseline and 43.04% for the full model.

| Full minus baseline | Difference | 95% interval |
|---|---:|---:|
| Recall@1, percentage points | +1.01 | −1.62 to +3.79 |
| Natural log loss | −0.0466 | −0.1040 to +0.0023 |
| Multiclass Brier score | −0.0241 | −0.0412 to −0.0089 |
| Ten-bin expected calibration error | +0.0052 | −0.0220 to +0.0339 |

Lower is better for the three probability metrics. The full model made 136 predictions above 90% confidence, of which 134 were correct, versus 88 correct out of 90 for the baseline. Better Brier score can reflect better separation of candidates even when calibration error increases. Intervals use 20,000 paired bootstrap resamples of stations within each mission or simulated region. They condition on these benchmarks. The ECE interval and station-balanced analysis are supplementary. There is no adjustment for multiple comparisons.

## Which component helped?

* **Position uncertainty.** In the full model, allowing offsets recovered 21 additional photographs compared with a separate fit restricted to the center. The paired recall difference was +1.77 points (+0.18 to +3.35). The Brier difference was −0.0198 (−0.0333 to −0.0048). Position uncertainty also improved Brier scores in the skyline-only and native dense comparisons.
* **Scale averaging.** With position uncertainty and uniform weights, adding the second scale recovered 12 more matches. The recall interval for the change spans −0.47 to +2.62 points. The model without averaging still uses both grids to estimate reliability.
* **Pixel reliability.** The uniform-weight variant recovered six more matches than the full model. The full-minus-uniform interval spans −2.07 to +1.25 points. Removing reliability while retaining the full model's weights and scales gave only 509 hits. The comparison depends on recalibration. Each row above was fit separately on simulation, and the highest Apollo row is exploratory.

## How the model works

The [protocol](ms_plan.md), [parameters](ms.json) and code were [frozen before the new Apollo run](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/9f93e78). Earlier studies used the same missions and simulation regions. No Apollo labels enter training. We chose the model in light of earlier experiments, so this is a frozen comparison on reused benchmarks.

For each candidate station we put probability 0.5 at the nominal camera position and 0.125 at each of four offsets 60 m north, east, south and west. This discrete prior has a standard deviation of 30 m on each axis. It cannot describe arbitrary continuous translations. The attitude solver picks the best heading, pitch and roll against the nominal terrain skyline for each offset. The center reproduces the existing [dense](../dense/README.md) solution. The other four use the [offset skyline banks](../probabilistic_dem/render.py). Ground evidence uses the same pose and offset as its skyline.

We render first intersections, normals and candidate crater rims from the original terrain grid and a smoothed copy. Gaussian smoothing has a standard deviation of 1.8 grid cells on the regional grid (144 m in simulation and 90 m on Apollo) and 24 m for the local 2 m Apollo 15 map. We retain the resolution of the rendering grid. The [earlier resolution test](../joint/README.md) used block averaging and reconstruction. On Apollo 15 we recenter the local grid at each offset to sample the observer height at the correct map spacing. Ground geometry is blended with the regional field between 1.4 and 1.8 km. Apollo 16 and 17 have regional coverage only.

Let $d_1,d_2$ be the depths in metres at one pixel and $r=\min(d_1,d_2)$. The reliability weight is

$$
q=\frac{r}{r+300}\frac{1+\min(d_1,d_2)}{1+\max(d_1,d_2)}.
$$

The range factor discounts nearby surfaces that move rapidly in the image as the observer shifts. The second factor penalizes disagreement about which surface is visible. Missing terrain has zero weight. This is a heuristic, not an estimated probability of visibility. The 300 m scale was fixed before simulation scoring. For example, with identical depths a 30 m surface gets weight 0.091 and a 3 km surface gets 0.909. We use these weights inside the ridge and rim contrast averages and the normalized shading correlation.

Average corresponding features across the two grids before choosing the best of sixteen common solar directions. For station $s$ and position index $j$, let $x_{sj}$ be the resulting skyline, ridge, rim and lighting scores divided by their training scales. The station logit is

$$
z_s=\log\sum_j \pi_j\exp(w^\top x_{sj}).
$$

A softmax over stations gives the final distribution. We used training RMS variation across candidates at the central position, floored at 0.01 per channel. The full coefficients were 1.090, 0.311, 0 and 0.502. The rim contribution vanished during calibration. The regularized fit uses two starts and bounds each coefficient between 0 and 8. Position weights are normalized discriminative scores. They are not independently calibrated camera-location probabilities.

## Simulation checks

We used the [dense splits](../dense/README.md) with 288 training images from four even regions and 288 test images from four odd regions. The views cover 8° N, 32° N, 35° S and 86° N. Each of 48 held-out stations supplies three views, each paired with an obstructed version. The new model recovered 78 clear and 49 obstructed images. The baseline recovered 86 and 57. The inherited latitude strip boundary artifact still affects some long rays.

The displacement intervention rerendered the same 144 held-out clear views twice, using zero and twice the originally sampled lateral camera translation. Terrain perturbations, attitude, Sun direction and random texture and noise draws were fixed within each triple. These repeated measures do not increase the number of independent sites.

| Translation | Baseline hits | Position only | Full | Baseline / full log loss | Nominal / inferred position RMSE |
|---|---:|---:|---:|---:|---:|
| Zero | 89 | 86 | 81 | 1.233 / 1.227 | 0.00 / 6.94 m |
| Original | 86 | 83 | 78 | 1.266 / 1.254 | 40.46 / 38.71 m |
| Doubled | 83 | 82 | 82 | 1.351 / 1.331 | 80.91 / 77.47 m |

Position RMSE uses the posterior mean conditional on the true station for diagnosis only. Retrieval must infer the station. The estimator displaced a correctly centered camera by about 7 m RMS. At larger offsets it moved in a helpful direction on average, with only modest reductions in error. The simulated offset triples share the same map error and attitudes, which limits generalization.

## Reproduction

With Python 3.11+ and NumPy, run these commands in this directory.

~~~sh
python ms_eval.py
python ms_check.py
python summary.py
~~~

The first two scripts verify the frozen manifest, compute retrieval and calibration metrics, check analytic derivatives against finite differences and compare pixel hashes and central poses to the earlier study. The last creates the supplementary chart and [station counts](stations.csv). In a separate scratch sibling folder without the lock, use `python ms_eval.py fit` with the scripts and simulation archives to reproduce calibration. The fit uses only ms0, ms2, ms4 and ms6.

For fresh inference, use Linux fork multiprocessing with the [dense setup](../dense/README.md), the [probabilistic DEM banks](../probabilistic_dem/README.md), external imagery, DEMs, the compiled solver and existing dense evidence. Copy ms_collect.py, ms_pairs.py, ms_eval.py, ms_check.py, ms_plan.md, ms.json and ms.sha256 into a scratch copy of dense/. Run there with the multiscale scripts present.

~~~sh
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
python ms_collect.py 0 1 2 3 4 5 6 7
python ms_pairs.py
python ms_collect.py 15 16 17
~~~

Copy the resulting ms*.npz back into the scratch multiscale folder for scoring. The displacement archive contains the two offset columns of the first settings row per station from sim0 through sim7. The msp files store the zero-offset batch followed by the doubled batch. The pose array stores skyline score, yaw, pitch and roll. Ground axes are query, station, offset, scale, reliability choice and channel. Channels are ridge contrast, rim contrast and 16 solar correlations. The freeze covers new scripts, plan, parameters and selected dense dependencies. It excludes external rasters, scans, solver binary and map banks.
