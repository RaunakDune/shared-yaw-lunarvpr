# Terrain covariance and hidden skylines

**The frozen model did not improve both endpoints.** It identified 504 of 1,184 Apollo photographs versus 506 for visibility alone. Its mean negative log likelihood (NLL) improved by 0.0083 nats. Neither difference was clearly resolved by a station bootstrap. The more informative contrast is with the independent control. Sharing the same field across rays recovered 33 correct matches relative to adding the same marginal uncertainty independently.

[Freeze commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/0c0f605) · [Pre-Apollo plan](plan.md) · [Temperatures](temperature.json)

## Apollo results

The historical visibility-only control reproduced all 1,184 station predictions. We refitted its temperature on the expanded simulation sample for a fair comparison. The camera and map inputs follow the [previous photo protocol](../perspective/protocol.md). Ties and abstentions count as misses, and the probability metrics give uniform credit for uninformative ties.

| Mission | Visibility | Independent | Terrain | Visibility → terrain NLL | Visibility → terrain ECE |
|---|---:|---:|---:|---:|---:|
| Apollo 15, 261 | 112 | 92 | 107 | 1.571 → 1.587 | 12.07% → 12.23% |
| Apollo 16, 348 | 102 | 93 | 100 | 2.022 → 2.032 | 5.51% → 8.24% |
| Apollo 17, 575 | 292 | 286 | 297 | 1.518 → 1.487 | 6.81% → 5.22% |
| Total | 506 | 471 | 504 | 1.678 → 1.669 | 5.66% → 4.68% |

| Model | Recall@1 | NLL ↓ | Brier ↓ | ECE ↓ | Correct above 90% confidence |
|---|---:|---:|---:|---:|---:|
| Visibility only | 42.74% | 1.6776 | 0.6654 | 5.66% | 162/171 |
| Independent shifts + visibility | 39.78% | 1.6755 | 0.6829 | 5.08% | 123/123 |
| Shared field + visibility | 42.57% | 1.6693 | 0.6628 | 4.68% | 170/179 |

The shared field gained 25 matches and lost 27 against visibility alone. On Apollo 15, six net losses came from the lunar module site. On Apollo 17 it gained five without a loss. The 90% confidence threshold accepted 15.1% of frames with the shared field. The independent variant accepted only 10.4%, of which 105/123 were from Apollo 17. The observed zero failures in that subset cannot be assumed to hold on a new mission. ECE uses ten equal-width bins. It can improve even when retrieval accuracy decreases.

We resampled whole stations within each mission 20,000 times. The 95% percentile interval for the terrain-minus-visibility difference was −1.57 to +1.07 percentage points in accuracy and −0.0371 to +0.0192 nats in NLL. Against independent shifts the accuracy interval was +0.17 to +5.61 points. These intervals are conditional on the three missions and the chosen field draws. They exclude simulation fitting uncertainty.

## Synthetic results

| Held-out input | Queries | Visibility | Independent | Terrain |
|---|---:|---:|---:|---:|
| Clean | 108 | 75 | 65 | 68 |
| Foreground only | 108 | 67 | 59 | 61 |
| Angular error | 108 | 37 | 37 | 39 |
| Angular error and foreground | 108 | 32 | 34 | 34 |
| Elevation perturbation | 72 | 44 | 39 | 44 |
| Elevation perturbation and foreground | 72 | 31 | 31 | 31 |
| Total | 576 | 286 | 265 | 277 |
| NLL | | 1.691 | 1.743 | 1.710 |
| ECE | | 9.24% | 8.37% | 7.84% |

The terrain model recovered four net hits on smooth angular error cases, but lost thirteen on clean and foreground-only views. It tied the visibility baseline on both new elevation perturbation conditions. Model-specific temperatures were 5.912, 6.881 and 5.682 respectively. The method has no demonstrated advantage for closing the real-image retrieval gap.

## Geometry diagnostic

A map-only check compares the points at bearings 1.5° apart, approximately one sampled ray interval near the image centre. Across nominal maps, median point separation was 616 m on Apollo 15, 194 m on Apollo 16 and 338 m on Apollo 17. The corresponding median kernel values were 0.048, 0.741 and 0.402. The three synthetic calibration regions had median separations of 84, 84 and 171 m. A single length scale can give very different dependencies across landscapes. These are geometry predictions, not measured correlations of real residuals. Matching the calibration distribution of ridge distances would be a useful next control.

## Numerical sensitivity and selective retrieval

These checks followed the frozen run. The two eight-draw halves agreed on 971/1,184 station decisions. Changing the quadrature from 1,440 headings with 5 × 5 nodes to 720 headings with 3 × 3 nodes preserved 1,125 decisions. An independent serial float64 calculation checked the four integrated channels at one sample per mission. The largest absolute log difference was below 0.00014. This validates arithmetic on the sampled cases. It does not establish convergence.

We generated three additional independent sets of frequencies and coefficients and retained the frozen temperature. Every 16-draw group contains eight antithetic pairs. The separate groups gave 504, 513, 507 and 510 hits. The two disjoint 32-draw averages agreed on 1,075 predictions. The 64-draw average differed from the frozen prediction on 104 photographs.

| Terrain integration | Apollo 15 | Apollo 16 | Apollo 17 | Total | NLL | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen 16 draws | 107 | 100 | 297 | 504 | 1.6693 | 0.6628 | 4.68% |
| Exploratory 64 draws | 113 | 100 | 296 | 509 | 1.6551 | 0.6589 | 4.03% |

Against visibility only, the exploratory 64-draw station intervals were −0.90 to +1.44 percentage points for accuracy and −0.0478 to −0.0006 nats for NLL. The shift in hit count across runs exceeds the apparent three-hit gain. The 64-draw result does not supersede the primary endpoint.

At equal coverage, selecting the top quarter by confidence within each mission produced 243/296 correct matches for the frozen terrain model versus 237/296 for visibility only. At half coverage the order reversed, with 386/592 versus 391/592. There is no consistent advantage across acceptance rates.

## Model

For each observer offset and bearing, ray casting returns the point attaining maximum elevation. If $r$ is its horizontal distance, $a$ its bearing and $h$ its elevation angle, use local coordinates

$$X=(r\sin a,\ r\cos a,\ r\tan h).$$

The vertical-error field has a squared-exponential covariance with 250 m length scale. The angular response to a small vertical displacement at fixed horizontal range is $\cos^2(h)/r$ radians per metre. We use a 2 m vertical standard deviation and cap the resulting angular standard deviation at 0.25°. With angles converted consistently, the target kernel is

$$K_{ij}=\sigma_i\sigma_j\exp[-\|X_i-X_j\|^2/(2\ell^2)].$$

The field lives on the terrain points, so rays need not be adjacent to share an error. The scale and length are assumptions. They were not estimated from real lunar residuals. The field acts on visible elevations, with no change of winning ridge at inference. A different ridge can win in the perturbed simulation.

We approximate the kernel with 256 random frequency pairs per candidate map, sampled from $N(0,I/\ell^2)$. The cosine and sine features are scaled by $1/\sqrt{256}$. Eight independent Gaussian coefficient vectors and their negatives give 16 field draws per map. We interpolate baseline angles and use the nearest 0.1° map sample for the field. The covariance applies to the added latent field. The heavy-tailed residual model itself has infinite variance.

For every attitude and observer position, integrate a [two-state visibility chain](../correlated/README.md) with the same transitions and hidden emission as before. For a visible ray, add the field value to the map-minus-query angular residual before applying the Student-t likelihood. Compare three variants.

1. **Visibility** uses the original residual.
2. **Independent** averages the visible emission over the 16 shifts separately at each ray, then integrates the visibility chain.
3. **Terrain** integrates the visibility chain separately for each shared field realization and averages the resulting likelihoods.

The second and third use exactly the same per-ray empirical distribution. Their difference tests dependence across rays. The [attitude, observer and error-scale integrals](../uncertainty/README.md) are otherwise unchanged, including the frozen local quadrature proposal. The same draws are reused across queries for each map.

## Simulation-only calibration

The earlier [paired simulation](../correlated/README.md) contributes 864 cases. Another 288 cases use perturbed elevation maps. At each of the 72 sites, a Gaussian-smoothed random vertical displacement on a 50 m local grid perturbs the ground at the camera and the terrain along every ray before horizon extraction. The random correlation length spans 120–550 m and vertical SD spans 0.5–5 m. Two new camera poses each yield an unobstructed and an obstructed view. These are silhouettes derived from the same orbital product as the reference. Cases share sites and poses.

We fitted one temperature per variant by log-loss minimization on Imbrium, northern farside and north polar simulations alone. Tranquillitatis, southern farside and south polar simulations were reserved from fitting. The new camera poses and all field draws have fixed random seeds. No Apollo labels or outcomes entered calibration. We retained the existing camera, contour, position and visibility assumptions from earlier studies. These missions were previously examined.

## Reproduction

Use NumPy and Python 3.11 or newer in this directory for the archived results.

~~~sh
python metrics.py
python check.py
python geometry.py
python robustness.py
~~~

The first command checks the input hashes, refits the simulated temperatures in memory, checks them against the frozen file and computes the primary results. The second reproduces one GPU evidence component per mission using float64 and a serial visibility filter. The last command rebuilds [equal-coverage results](coverage.csv).

To refit from archived contours on Linux, use the [CUDA environment](../uncertainty/README.md) and one assigned GPU per process. Run the following sequentially in this directory. The build step creates pose.cu from the existing solver and visibility routines. The simulation step requires the archived [paired cases](../correlated/cases.npz), perturbed cases and range arrays. The three calibration regions and test regions are named explicitly. The photo run checks the model and input hashes before inference.

~~~sh
python infer.py build sim Imbrium far_n north Tranquillitatis far_s south
python infer.py photo 15 16 17
python repeat.py 15 16 17
python robustness.py pack
~~~

The check-in includes separate integrated scores for the first two eight-field groups, plus the six extra groups in draws15.npz through draws17.npz. The sensitivity analysis averages likelihoods, never log scores. To recreate the supplemental synthetic images and terrain point distances run **python perturb.py** and **python ranges.py sim 15 16 17** after preparing the original rasters and dependencies as in [banks.py](../uncertainty/banks.py). The range script confirms that every recomputed horizon angle matches the original maps before saving distances. The maximum observed absolute difference was below 0.000001°. Regenerating compressed files can change byte hashes. Keep the archived files for freeze verification.
