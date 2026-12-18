# Identifying an Apollo station from a panorama

**The joint model identified 46 of 52 panoramas (88.46%) using twelve photographs each.** Summing independent frame scores identified 45. Sharing the observer position while letting lighting vary identified 46. This experiment shows the value of combining views. It does not establish an additional gain from enforcing a common Sun direction.

[Pre-evaluation commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/49a4d2f) · [Protocol](plan.md) · [Calibration](calibration.json) · [Individual decisions](decisions.csv)

## Frozen comparison

Each query is a known panorama. The candidate set has nine stations on Apollo 15 and eleven each on Apollo 16 and 17. We sort by frame identifier and select twelve evenly spaced indices including the endpoints. All methods see the same 624 selected photographs. Ground truth is used for evaluation. The table reports correct panorama counts and probability scores, where lower log loss, Brier score and ten-bin calibration error are better.

| Method | Simulation /48 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Skyline score sum | 43 | 10 | 12 | 20 | 42 | 0.752 | 0.278 | 0.108 |
| Horizon vector | 27 | 12 | 7 | 15 | 34 | 1.734 | 0.736 | 0.434 |
| Vote | 44 | 10 | 8 | 20 | 38 | 0.892 | 0.343 | 0.107 |
| Sum of best-light frame scores | 45 | 11 | 13 | 21 | 45 | 0.729 | 0.235 | 0.072 |
| Independent offsets and lights, marginalized | 46 | 12 | 14 | 21 | 47 | 0.648 | 0.195 | 0.114 |
| Shared position only | 47 | 10 | 15 | 21 | 46 | 0.698 | 0.201 | 0.109 |
| Shared Sun only | 45 | 10 | 13 | 21 | 44 | 0.646 | 0.216 | 0.063 |
| Shared position and Sun | 46 | 10 | 15 | 21 | 46 | 0.694 | 0.223 | 0.114 |
| Scrambled Sun | 46 | 10 | 14 | 21 | 45 | 0.674 | 0.212 | 0.116 |
| Joint plus horizon vector | 45 | 10 | 14 | 21 | 45 | 0.692 | 0.211 | 0.080 |

Against the primary pooled baseline the joint method corrected three decisions and lost two. The difference was +1.92 percentage points (95% paired station bootstrap interval −7.14 to +11.76). Both methods averaged 88.71% when giving each of 31 stations equal weight. The log loss difference was −0.036 (−0.141 to +0.052) and the Brier difference was −0.012 (−0.073 to +0.042). The joint method made 29 decisions above 90% confidence, 27 correct. Pooling made 31, 29 correct. We resampled stations within missions 20,000 times. Secondary comparisons are exploratory.

Sharing the Sun direction fixed one error and introduced one relative to shared position alone. The corresponding recall interval spans −5.88 to +5.56 points. The best count came from summing per-frame evidence after marginalizing each frame's offset and light separately. All these methods assume a common station.

## How many photographs?

| Photographs from each panorama | First only | 3 | 6 | 12 | All (12–37) |
|---|---:|---:|---:|---:|---:|
| Joint | 16 | 29 | 43 | 46 | 45 |
| Independent best-light score sum | 15 | 31 | 43 | 45 | 46 |
| Shared position only | 16 | 30 | 43 | 46 | 47 |
| Skyline sum | 17 | 27 | 43 | 42 | 42 |
| Horizon vector | 14 | 16 | 27 | 34 | 35 |

Each column has 52 decisions. The evenly spaced subsets are not necessarily nested. The all-frame condition uses all 1,184 photographs and the twelve-view temperature. Across 32 random draws of twelve frames per panorama, joint retrieval averaged 42.78 hits (40–46), versus 43.00 (41–47) for pooling. The primary result is sensitive to which views are included.

Scoring every photograph as its own query gives 514/1,184 with marginalized light and offset, 527/1,184 with best-light scoring, 505/1,184 with skyline geometry and 367/1,184 with the horizon vector. These individual-image rates have a different unit of evaluation from the panorama rates.

## What the errors reveal

Three of six joint errors were Apollo 15 ALSEP panoramas assigned to the Lunar Module. The other errors were A15-10 assigned to 9a, A16-6 to 5 and A17-7 to 5. The four Apollo 15 errors repeat the [earlier geometric panorama study](../TerrainPose/README.md#panoramas-and-failure-cases). The vector matcher recovered two of the three ALSEP panoramas and A16-6. Its Apollo 15 result motivates testing the descriptor on ambiguous nearby station pairs in new data. It performed worse overall and adding it to the full model cost one hit. No gain is established for the fixed fusion rule.

## Simulation and transfer

The new renderer produced 96 twelve-frame sweeps at the [existing sites](../probabilistic_dem/README.md), with one underlying terrain perturbation, camera location and Sun vector per sweep. Heading advances were 17° to 30° in either direction with jitter. Each frame randomized pitch, roll, texture, contrast and noise, with a 35% chance of obstruction. The underlying map and rendering assumptions overlap with the matcher. The previous latitude strip boundary limitation applies. A pilot mixed up angular advance and grid spacing during shadow computation. We discarded it and regenerated all sequences with separate variables and numerical runtime warnings treated as errors.

Only the 48 even-block sequences were used to fit inverse temperatures. On 48 held-out sequences, the full model recovered 46 stations and the conditional solar azimuth estimate fell within 45° of truth in 43 cases given the true station. There is no independent Apollo Sun-angle validation here. Apollo score differences alone cannot establish physical recovery of lighting.

## Model and controls

We use the per-view skyline fits, ridge responses and rendered shading correlations from the [multiscale study](../multiscale/README.md). The original uniform-pixel coefficients were fitted on simulation alone. We treat the known panorama membership as input and the station as unknown. Station-bearing text in group identifiers is used only for equality grouping. Scoring receives numerical arrays, never the group names or frame identifiers.

For frame $i$, station $s$, observer offset $j$ and Sun vector $l$, let $u_i(s,j,l)$ be the weighted sum of the skyline score, internal ridge and rim contrast and illumination correlation averaged across two ground grids. The prior on the center is 0.5 with 0.125 each at the four 60 m cardinal offsets. The Sun grid spans eight azimuths in world coordinates at elevations of 10° and 25°. We estimate a separate camera attitude from the skyline at each offset in each frame. The physical constraint applies to position and illumination. We do not enforce camera rotation increments or stitch the images.

$$
z_s=\frac{1}{\sqrt{n}}\log\left[\sum_j\frac{\pi_j}{16}\sum_l\exp\left(\sum_{i=1}^n u_i(s,j,l)\right)\right].
$$

The station distribution is softmax of a fitted scalar times these logits. This is a discriminative score. Frames overlap, so treating their scores as independent log likelihoods could yield excessive confidence. The square-root scaling and simulation temperatures are empirical. The Sun grid does not use mission time, metadata about the actual Sun or calibrated photometry.

The primary comparison (pool) chooses the best light for each frame and offset, marginalizes the offset separately in each frame and sums the resulting station scores. The position control marginalizes the light independently per frame at one shared position. This isolates solar consistency more directly. The scrambled control cyclically shifts world azimuth by 135° per frame. Votes count unique single-image winners. A weak skyline gives constant evidence, and tied first places count as misses.

## Horizon representation

The [vector matcher](sky_vector.py) interpolates gaps in the 96-column horizon measurement and removes a linear trend to reduce sensitivity to pitch and roll. It concatenates the residual elevation and symmetric differences at three spacings into 384 components. Each band receives separate contrast normalization with a floor for flat terrain. We use regularized cosine similarity, related to spectral angle matching, against perspective samples of the nominal station skyline at 720 headings. This baseline uses a level-camera approximation and no iterative attitude fitting. The input is a single-band shape trace. No multispectral observations or learned appearance features are used. The fusion control adds five times the summed descriptor similarity to the unscaled joint score.

## Reproduction

From this directory run `python sequence.py` and `python checks.py` with NumPy. The second command writes [per-panorama decisions](decisions.csv) with zero-based candidate indices in the map order and −1 for ties. It checks that each photograph occurs once, reproduces the original single-image hits, verifies order invariance of all physical scores and enumerates the 80 latent combinations independently. The 32 random subset draws are sensitivity checks on the same panoramas.

For a new fit, copy the panorama directory to a scratch sibling without freeze.sha256 and run `python sequence.py fit`. Fresh synthetic generation requires the [multiscale inputs and Linux setup](../multiscale/README.md). From a scratch copy of dense/ with ms_collect.py available, run pan_sim.py with OpenMP limited to 16 threads and OpenBLAS to one. Copy pset0.npz through pset7.npz into the scratch panorama directory. The profiles_pan.npz array T stacks bank[:,0,0] from the eight probabilistic DEM simulation blocks. The archive stores pose scores, two-scale ground responses, skyline samples and simulated angles rather than raw images.

The manifest covers the new code, plan, calibration, simulation data and selected inherited inputs. The Apollo per-frame evidence was already available before this freeze. The 52 panoramas come from previously studied missions. A different mission would provide a stronger test of generalization.
