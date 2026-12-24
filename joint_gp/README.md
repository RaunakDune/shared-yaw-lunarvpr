# Joint camera motion and terrain bundle adjustment

**The joint fit slightly reduced relative camera errors in simulation. It left every Apollo station decision unchanged.** Simulation calibration selected zero weight for the new terrain score. Two further tests forced terrain evidence into the classifier and repeated the skyline search with the corrected camera rotations. Neither recovered a missed station. The masked robust bundle remains the best tested baseline at 48/52.

[Protocol](plan.md) | [Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/44edc8a) | [Settings](config.json) | [Predictions](predictions.csv) | [Summary](summary.csv) | [Paired comparisons](paired.csv)

## Frozen geographic comparison

The analysis uses [archived masked feature tracks](../structure/README.md) and the same 1,184 Apollo photographs grouped into 52 panoramas. Each competes against candidate stations from its own mission, with 31 stations across all missions. The pivot model works within one panorama. The earlier robust bundle also uses links between panoramas. The Apollo missions have informed prior research decisions. This freeze covers the current test.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Log loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Pivot or calibrated fallback | 11 | 15 | 20 | 46 | .9932 | .1967 |
| Forced joint terrain score | 11 | 15 | 20 | 46 | .9954 | .1972 |
| Forced score with pose held at fitted value | 11 | 15 | 20 | 46 | .9983 | .1980 |
| Reversed relief | 11 | 15 | 20 | 46 | .9948 | .1975 |
| New skyline search | 11 | 15 | 20 | 46 | .9947 | .1953 |
| Robust bundle or calibrated fallback | 11 | 16 | 21 | 48 | .8236 | .1248 |
| Bundle plus forced joint terrain | 11 | 16 | 21 | 48 | .8240 | .1258 |
| Bundle plus skyline score change | 11 | 16 | 21 | 48 | .8272 | .1235 |

The unweighted terrain log likelihood ratio uses coefficient 1. The calibrated value of 0 necessarily preserves the baseline. The other comparisons were specified after simulation calibration and before Apollo evaluation. The robust bundle tests add the change in pivot logits to the archived bundle logits. They do not refit the cross-panorama network. Small changes in probability scores disagree across metrics. All within-panorama methods identified 47/48 held-out simulation sweeps.

## Last-view prediction

We omitted the last observation of every reserved track at once. A successful prediction lies within a bearing chord distance of 0.015 (about 0.86 degrees). We evaluated tracks with at least three observations connected by the camera solution. Initial feature association had access to the full sequence. The test measures consistency conditional on matching.

| Method | Apollo 15 /485 | Apollo 16 /767 | Apollo 17 /2152 | Total /3404 |
|---|---:|---:|---:|---:|
| Ground plane | 421 | 708 | 1,700 | 2,829 |
| Previous linear Bayesian model | 411 | 695 | 1,561 | 2,667 |
| New solver, cameras fixed | 418 | 702 | 1,668 | 2,788 |
| Rotation corrections only | 417 | 702 | 1,586 | 2,705 |
| Translation corrections only | 421 | 705 | 1,660 | 2,786 |
| Independent terrain residuals | 423 | 711 | 1,568 | 2,702 |
| Joint motion and correlated terrain | 416 | 706 | 1,593 | 2,715 |

The joint model gained 48 successes over the earlier linear model. Holding the cameras fixed in the new solver gained another 73, with the largest difference on Apollo 17. Averaging success rates equally over panoramas, joint minus fixed was -1.37 percentage points (95% percentile interval -2.36 to -0.32) and joint minus flat was -3.66 points (-5.69 to -1.66). We resampled stations within missions 20,000 times. Repeated views share geometry and the cross-panorama bundle creates additional dependencies. [Track errors](angles.csv) and [counts](predictive.csv).

## What changed in simulation?

In a post-freeze [relative pose diagnostic](pose_check.csv) across 528 adjacent camera pairs, joint adjustment reduced mean angular error from 0.548 to 0.537 degrees and mean relative translation error from 3.29 to 3.16 cm. We expressed each displacement in the first camera's frame to avoid arbitrary global orientation. The [Apollo correction magnitudes](motion.csv) had medians of 0.153 degrees and 1.04 cm. We have no independent Apollo pose or depth truth to establish whether those changes were accurate.

For the following 4,320 held-out simulated tracks we used all reserved observations. Errors and interval widths are in inverse metres. The target coverage was 95%. The last two columns use the same scale factor selected for the joint fit.

| Model | Mean absolute error | Nominal coverage | Rescaled coverage | Mean rescaled width |
|---|---:|---:|---:|---:|
| Fixed pose | .04179 | 86.9% | 93.3% | .337 |
| Rotation only | .04145 | 90.8% | 95.9% | .363 |
| Translation only | .04435 | 87.6% | 93.8% | .341 |
| Independent terrain | .04327 | 93.8% | 97.8% | .436 |
| Joint | .04476 | 91.2% | 96.1% | .367 |

The earlier linear model had error .04774 and nominal coverage 61.1%. Flat ground had error .04167. The joint model's wider intervals improved coverage but its point estimates remained less accurate than fixed pose. The intervals are symmetric Gaussian approximations and can extend below zero. Coverage is a pooled diagnostic on correlated tracks. [Inverse depths](depth.csv) and [uncertainty](uncertainty.csv).

## Estimator

We preserve the earlier camera fit from four fifths of the tracks. The reserved fifth supplies the new joint adjustment. Unknowns are three orientation increments and three camera-center offsets per frame, a shared pivot radius change and inverse range for each landmark. The fitted centers allow departures from a circular pivot. Gaussian priors anchor the coordinate frame and scale. If d is the rotated anchor ray, C the updated center, q the inverse range and u the rotated observation, minimize the robust cost of

    e = unit(d + q (C_anchor - C_view)) - u
    cost = sum 4 log(1 + ||e||? / (4 sigma?)) + Gaussian prior penalties.

The terrain prior centers inverse range at the initial flat-ground intersection. A shared slope, exponential spatial covariance and independent scatter model departures from that surface. Prior locations and ground means remain fixed during refinement. The measured anchor bearing rotates with its camera. We use up to seven reweighted Gauss-Newton steps with backtracking and project inverse ranges to [0,1] per metre. The covariance uses the inverse reweighted normal matrix, ignoring active bounds and the uncertainty of the initial track selection. This is a local approximation.

For the terrain score, let K be prior depth covariance in inverse-range coordinates, V the corresponding marginal posterior covariance, z the estimated departure from the ground mean, and h a candidate map's mean shift. Define v = K??h. The mean-shift log likelihood ratio under the Gaussian approximation is

    v?z - (v?h - v?Vv)/2.

We average over landmarks, then integrate over the five previous observer offsets. The conditional control uses the inverse depth block of the precision matrix inverted in isolation. The separate skyline experiment rotates the original camera axes by the fitted increments, rebuilds the relative rotation links and repeats the previous pose search.

## Simulation fitting and replay

Blocks 0 and 2 fit terrain covariance and motion scales. Simulation supplied an 8 m correlation length, 0.350 degree per-axis orientation scale, 1.20 cm per-axis center jitter and 1.59 cm pivot-radius scale. Blocks 4 and 6 selected angular noise 0.008 and terrain amplitude multiplier 1 by robust final-view error. The 95th percentile of absolute standardized depth error was 2.794. All positive terrain weights increased station log loss on those 24 calibration sweeps. Odd blocks 1, 3, 5 and 7 and the three masked missions were reserved for testing.

Run `python replay.py` in joint_gp/ with NumPy 2 and Python 3.11+. It uses or rebuilds the prior ray and camera caches, checks frozen inputs and released scores, repeats calibration, verifies last-ray exclusion, and computes the supplementary pose diagnostic. The maximum directional Jacobian discrepancy in the simulation check was 2.6e-10 or less. The marginal inverse-depth covariance also matched direct Schur elimination. [Solver](bundle_gp.py), [calibration](calibrate.py), [evaluation](trial_joint.py), [checks](audit_joint.py).
