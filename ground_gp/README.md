# Ground-constrained inverse depth with spatial terrain residuals

**Flat ground predicted the last observation more often than the fitted Bayesian model. The robust bundle remained the strongest station classifier.** Terrain correlation helped relative to independent residuals on the photographic prediction task, but cost two station decisions. In simulation, replacing fitted camera geometry with true poses more than halved inverse-depth error.

[Protocol](plan.md) | [Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/5d631ba) | [Calibration](config.json) | [Predictions](predictions.csv) | [Paired intervals](paired.csv) | [Inverse depths](inverse_depth.csv)

## Frozen station evaluation

The [previous study](../structure/README.md) provides feature tracks from fiducial-masked Apollo photographs, the camera fit and skyline hypotheses. We evaluated all 1,184 images grouped into 52 panoramas at 31 candidate stations across three known missions. These missions have informed previous experiments. The freeze applies to this comparison. The pivot model uses one panorama at a time. The archived robust bundle also uses links across panoramas.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Pivot | 11 | 15 | 20 | 46 | .993 | .197 |
| Correlated residuals | 10 | 14 | 20 | 44 | 1.137 | .239 |
| Independent terrain residuals | 11 | 15 | 20 | 46 | .999 | .196 |
| Fixed pivot radius | 10 | 14 | 20 | 44 | 1.137 | .239 |
| Reversed map relief | 11 | 13 | 19 | 43 | 1.170 | .262 |
| Capped training residuals | 7 | 8 | 19 | 34 | 3.512 | .483 |
| Robust bundle | 11 | 16 | 21 | 48 | .824 | .125 |
| Bundle plus correlated residuals | 10 | 15 | 21 | 46 | .909 | .177 |

For both baselines the new scores lost two correct decisions and recovered none. A paired station bootstrap with 20,000 resamples within missions gave a 95% percentile interval of -9.8 to 0 percentage points for each accuracy change. This is a small sample, with additional dependencies across stations for the bundle. On 48 held-out simulated sweeps the pivot and full models each identified 47, while reversed terrain identified all 48. The experiment provides little support for terrain-specific recognition. [Full table](summary.csv)

## Predicting a held-out photograph

We omitted the final ray of every reserved track simultaneously, including the last ray of two-view tracks. We scored the 3,404 connected tracks spanning at least three frames. Success requires a unit-bearing chord error below 0.015 (about 0.86 degrees). Initial feature association used the entire sequence, so this measures prediction conditional on successful tracking.

| Predictor | Apollo 15 /485 | Apollo 16 /767 | Apollo 17 /2152 | Total /3404 |
|---|---:|---:|---:|---:|
| First bearing rotated | 90 | 242 | 990 | 38.8% |
| Free triangulation | 375 | 582 | 990 | 57.2% |
| Ground plane | 421 | 708 | 1,700 | 83.1% |
| Independent terrain residuals | 410 | 684 | 1,535 | 77.2% |
| Correlated terrain residuals | 411 | 695 | 1,561 | 78.3% |
| Capped training residuals | 420 | 713 | 1,694 | 83.0% |

The correlated model recovered 720 more observations than triangulation but lost 162 relative to flat ground. With equal weight per panorama its gain over independent terrain residuals was 1.05 percentage points (station bootstrap interval +0.40 to +1.75). Its difference from the ground plane was -5.02 points (-7.11 to -2.88). Camera fitting already uses a soft ground prior on separate tracks. A tighter prior nearly matched the ground plane while producing poor station scores under the same geographic coefficient. Predicting a bearing and identifying terrain are distinct tests. [Ray-level errors](angles.csv) and [counts](predictive.csv)

## Model and simulation-only training

We exclude a seeded fifth of tracks from the preceding camera solution. For each reserved track the first ray d gives a nominal inverse range r = max(0, -d_up / 1.6). For another camera with observed bearing u, project perpendicular to u using P = I - uu?. The linear observation is

    y = -P d,    x = P (C_first - C_other),    y ? x (r + ?).

The least-squares scalar observation is sum(x?y) / sum(x?x). Its nominal variance is squared angular noise divided by sum(x?x). We inflate that variance for discrepancies above three prior predictive standard deviations. This robust approximation treats the initial bearing as fixed and ignores the resulting correlations between measurement errors.

The terrain prior sums a shared linear slope term, a Gaussian process with exponential covariance in horizontal distance between flat-ground intersections, and independent scatter. Horizontal range is limited to 100 m for covariance placement. Terrain covariance is zero across disconnected camera components. A separate rank-one term represents a 12% fractional uncertainty in the fitted pivot radius. Conditioning their sum on observed parallax updates slope, terrain residual and pivot jointly in a linear approximation. Camera rotations stay fixed. The exported physical inverse range excludes the pivot correction. The predictive range includes it. Estimates are clipped to [0,1] per metre, while standard deviations use the Gaussian approximation before clipping.

On simulated blocks 0 and 2 we learned covariance by profiling the Gaussian likelihood over correlation length, slope and independent scatter using 2,160 true inverse ranges. The fit selected 8 m. A secondary fit capped extreme training errors at half the geometry-dependent scale and selected 32 m. Blocks 4 and 6 selected angular noise 0.002 by robust final-ray error and geographic weight 4 by station log loss. The latter fell from 0.436 to 0.385 bits on only 24 calibration panoramas. All controls use the main settings. The simulator includes point dropout, noise, false measurements, motion jitter and perturbed terrain. It does not simulate the complete film matching process.

For station scoring we condition on all reserved rays. Each candidate DEM supplies a first-order inverse-depth mean shift at the ground intercept, using local relief clipped to ?1.6 m within 100 m. If u is the shift, W the inverse predictive covariance and e the observed departure from flat inverse depth, score (u?We - u?Wu/2) per measurable track. The map shift uses the candidate attitude while the common residual fit uses the local camera frame. This is an approximate likelihood ratio with fixed robust weights. We integrate it over the five archived offset hypotheses and add the resulting increment to either pivot or bundle logits.

## Camera geometry diagnostic

On the 4,320 held-out simulated tracks we reran inference with selected camera parameters replaced by ground truth after the frozen test. Mean absolute errors are in inverse metres. Interval coverage compares truth with the clipped estimate plus or minus 1.96 posterior standard deviations.

| Geometry | Inverse-depth error | Nominal 95% coverage | Final bearings /320 |
|---|---:|---:|---:|
| Estimated | .04774 | 61.1% | 296 |
| True centers aligned to estimated frame | .04597 | 59.4% | 295 |
| True rotations, fitted radius on rotated pivot | .03540 | 84.6% | 297 |
| True rotations and centers | .02189 | 90.5% | 300 |

Flat ground gave .04167 inverse metres with the fitted camera frame. True poses reduced posterior error by 54%, while changing only four final-bearing outcomes. The angle threshold can conceal substantial range errors. Replacing rotations also reorients the modeled pivot trajectory. The table is a sensitivity analysis, not an independent estimate of the effect of each parameter. Apollo has no surveyed track depths here. [Diagnostic results](diagnostic.csv)

## Reproduction

Run `python replay.py` from ground_gp/ with Python 3.11+ and NumPy 2. It reuses or rebuilds the prior camera caches, regenerates local rays, verifies frozen inputs and scores, repeats the calibration and diagnostic, and checks the two earlier photographic controls track by track. It also perturbs final observations to check that prediction excludes them. The raw caches are ignored by Git. [Model](posterior.py) and [evaluation](trial.py).
