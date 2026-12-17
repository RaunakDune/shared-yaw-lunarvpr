# Joint camera pose and illumination for lunar station retrieval

The joint model identified 494 of 1,184 Apollo photographs (41.72%). The single-pose baseline identified 509 (42.99%). Summing over more poses and lights did not close the simulation-to-real gap. The Apollo 15 resolution experiment also provides little support for attributing the earlier dense model's gains to fine-scale terrain.

## Frozen Apollo results

Each row reports exact station hits within mission. All methods use the same photographs. The first six rows use separate simulation fits without clipping. The last row reproduces the [earlier clipped model](../dense/README.md). Only the local Apollo 15 ground field changes in the separate resolution study below.

| Scoring rule | Apollo 15 /261 | Apollo 16 /348 | Apollo 17 /575 | Total | Log loss ↓ | Brier ↓ | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skyline, first pose | 113 | 93 | 299 | 505 | 1.6998 | 0.6724 | 0.0361 |
| Skyline, five poses | 114 | 94 | 299 | 507 | 1.7361 | 0.6773 | 0.0509 |
| First pose, best light | 126 | 85 | 298 | 509 | 1.6936 | 0.6726 | 0.0461 |
| First pose, sum over lights | 121 | 80 | 298 | 499 | 1.7001 | 0.6756 | 0.0492 |
| Five poses, best light per pose | 121 | 79 | 293 | 493 | 1.7212 | 0.6783 | 0.0529 |
| Joint sum | 118 | 79 | 297 | 494 | 1.7252 | 0.6795 | 0.0468 |
| Previous dense | 126 | 86 | 297 | 509 | 1.6986 | 0.6745 | 0.0529 |

Compared with the first-pose best-light model, the joint model corrected 26 and lost 41 matches. The paired change was −1.27 percentage points (95% station-bootstrap interval −2.95 to +0.44). The log loss increased by 0.0315 (+0.0010 to +0.0645). Brier changed by +0.0069 (−0.0005 to +0.0146). Above 90% confidence, joint had 119 correct out of 123 versus 88 out of 90. These intervals use 20,000 station resamples within each mission. They condition on the candidate lists and the three missions. Secondary contrasts are unadjusted.

The joint fit with only one, three or five candidate poses recovered 498, 492 and 494 photographs. Using the largest joint score instead of summing tied retrieval at 494 but increased log loss to 1.7754. With the same weights, moving from one to five poses changed 190 station predictions. The ranking changes did not lead to a net gain.

## Apollo 15 resolution test

The same 261 images, nine station candidates, skyline solutions and lighting grid were used at every spacing. We degraded the local 2 m NAC height field with station-centered square averages, then interpolated the coarser samples back to the same rendering grid. The renderer recomputes eye elevation at 1.6 m above the local ground, surface normals, depth and rim maps. The local field blends into an unchanged regional map between 1.4 and 1.8 km. Missing NAC samples retain the original regional fallback before averaging. The intervention applies to the ground renderer only. The 50 m condition is a degraded NAC map, not a separate regional DEM.

| Local spacing | Correct | Recall@1 | Log loss | Brier | ECE | Changed predictions vs 2 m |
|---|---:|---:|---:|---:|---:|---:|
| 2 m | 118 | 45.21% | 1.4743 | 0.6599 | 0.0619 | 0 |
| 10 m | 132 | 50.57% | 1.4648 | 0.6463 | 0.0675 | 34 |
| 30 m | 128 | 49.04% | 1.4403 | 0.6386 | 0.0461 | 43 |
| 50 m | 133 | 50.96% | 1.4433 | 0.6366 | 0.0564 | 53 |

Going from 2 to 50 m corrected 23 decisions and broke eight. The +5.75 point difference has a station-bootstrap interval from −1.60 to +12.50 points. The Lunar Module station accounted for 12 of the 15 net gains (35 to 47 hits out of 56). Excluding those photographs leaves 83 versus 86 correct out of 205. There is little evidence of a consistent benefit across stations.

As an exploratory check, the separately calibrated single-pose model recovered 126, 122, 122 and 126 photographs at the four spacings. The previous dense model recovered 126, 123, 123 and 127. This weakens the hypothesis that native 2 m ground detail explains the earlier Apollo 15 advantage. Coarser terrain could reduce sensitivity to station offsets or resemble the coarse simulation inputs more closely. Neither mechanism was isolated. The 50 m result is not substituted into the aggregate test.

## Model

The [pre-photo commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/490009c) fixes the [plan](plan.md), renderer, scoring code and [calibration](joint.json). All Apollo images and simulated regions were used in earlier work. This is a frozen follow-up on a reused benchmark.

Each candidate station supplies 720 heading solutions. The solver fits pitch and roll for each heading. Greedy selection retains five solutions at least 6° apart. Each solution projects internal ridge edges, candidate crater rims and 16 renderings of local solar incidence into the same camera. Lighting spans eight azimuths at 10° and 25° elevation. Cast shadows occur in the synthetic queries but are absent from the predicted illumination.

For station $s$, pose $k$ and light $l$, let $x_{skl}$ contain the skyline score, ridge contrast, rim contrast and shaded-image correlation. Divide each by its training scale. For each query the station logit is

$$
z_s=\log\left(\frac{1}{80}\sum_{k=1}^{5}\sum_{l=1}^{16}\exp(w^\top x_{skl})\right).
$$

A station softmax gives the prediction. The joint coefficients were 1.084, 0.136, 0.063 and 0.985 respectively. The model gives equal base mass to the retained combinations. It approximates pose uncertainty with a shortlist selected from the image. It does not integrate continuous pose volume, adjust camera translation or use a measured solar ephemeris. Weak skyline responses still lead to abstention. Ties count as misses.

## Synthetic checks

Training used 288 images from the even [dense study](../dense/README.md) blocks. The odd blocks supplied 288 test images. Each set contains 144 clear views and 144 paired obstructions. The original strip boundary limitation still applies.

| Test measure | Single pose, best light | Joint |
|---|---:|---:|
| Clear hits | 86 | 87 |
| Obstructed hits | 57 | 56 |
| Total | 143 | 143 |
| Log loss | 1.6160 | 1.6182 |
| Brier | 0.6071 | 0.6165 |
| Calibration error | 0.0711 | 0.0636 |

At the known station the first heading fell within 10° of truth for 165 images. At least one of five headings passed for 206, but the highest scoring pose and light combination passed for 164. Its solar azimuth fell within 45° for 140 images. These are diagnostics using simulated truth only. The retrieval system receives neither station nor angle labels. The shortlist often contains useful alternatives that the scoring function fails to select.

## Reproduction

From this directory run `python analysis_joint.py` and `python audit_joint.py` with Python 3.11+ and NumPy. The second script checks the logit derivative against finite differences, independently sums over joint hypotheses, checks pose separation and compares each photograph batch to the previous pixel hash and first pose. The archived arrays contain the unscaled skyline score and three angles per pose, ridge and rim contrast followed by 16 lighting correlations, visibility and the image batch hash.

For a fresh fit copy analysis_joint.py and joint0.npz through joint7.npz plus truth_sim.npz into a new sibling directory without a lock and run `python analysis_joint.py fit`. The truth archive contains the first five settings for each held-out simulated camera before obstruction duplication, stacked by block 1, 3, 5, 7. It is read only after fitting.

For fresh measurement use a scratch copy with the [dense study inputs and compiled solver](../dense/README.md), including the earlier evidence archives. From joint/ on Linux with fork multiprocessing run

~~~sh
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
ln -s ../dense/{measure.py,terrain.py,solver.so,sim?.npz,evidence*.npz} .
python collect.py 0 1 2 3 4 5 6 7
python collect.py 15 16 17
~~~

The collector writes joint*.npz into the working directory. The freeze covers the model, new scripts, plan and selected dense dependencies. External images, rasters and solver binary are required for rerendering. The archived evaluation uses CPU only.
