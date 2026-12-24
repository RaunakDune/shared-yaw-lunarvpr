# Robust observation models for lunar station recognition

**Modeling outliers improved the fit to photographic residuals. It did not improve station recognition over the masked pivot baseline.** The spatial model trained with simulated disturbances assigned zero gain to candidate map relief. Requiring a nonzero map signal yielded a small log-score gain over uniform guessing, with uncertainty intervals spanning zero.

[Protocol](plan.md) | [Initial freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/13152fb) | [Numerical fallback](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/bbc39bf) | [Settings](config.json) | [Summary](summary.csv) | [Intervals](intervals.csv)

## Do the residual models predict the photographs?

We reused the [short-baseline observations](../relief_limits/README.md) from 1,184 fiducial-masked photographs, grouped into 52 panoramas at 31 candidate stations. The images retain their earlier film calibration. Each query competes within its mission. These are recurring research benchmarks. The previous camera fit excluded the reserved tracks used here.

The first column measures log density at the correct station center, averaged first over transformed scalar residuals and then over panoramas. Higher is better. The next columns revisit the closest nominal alternative chosen using the true station, a diagnostic separate from full-gallery retrieval.

| Observation model | Mean log density | Expected binary wins | Actual binary wins |
|---|---:|---:|---:|
| Original Gaussian | -30.897 | 99.2% | 23/52 |
| Scaled Gaussian | -4.422 | 91.6% | 23/52 |
| Student t | -2.735 | 97.4% | 19/52 |
| Gaussian mixture | -2.881 | 97.5% | 17/52 |
| Spatial Student t, forced map signal | -2.612 | 91.3% | 16/52 |
| Spatial Student t, original simulation only for fitting | -2.601 | 71.1% | 24/52 |
| Spatial Student t, learned signal | -2.584 | 50.0% | 52 ties |

The learned model estimates no map signal and gives every candidate the same score. Its apparent agreement at 50% comes entirely from assigning half credit to ties. The forced spatial model also scored the correct map slightly worse than a flat template under its own noise parameters (-2.612 versus -2.585). Modeling heavy tails alone leaves a large gap between predicted and observed discrimination. [Pair diagnostics](pair_model.csv) and [model summary](model_summary.csv).

## How much geographic information survived?

For each panorama with M candidate stations and true label y we measure log gain as log2(M p(y)). Positive values reward better predictions than the uniform distribution. This is an empirical scoring comparison. It is not a direct measurement of mutual information, especially with unequal station frequencies and candidate-specific skyline attitudes.

| Robustly calibrated center score | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Gain in bits per panorama | 95% interval |
|---|---:|---:|---:|---:|---:|
| Learned spatial signal | all tied | all tied | all tied | 0 | degenerate |
| Forced spatial signal | 1 | 1 | 2 | .0645 | -.0042 to .1259 |
| Bounded track score | 1 | 1 | 2 | .0672 | -.0261 to .1522 |
| Original-only spatial fit | 2 | 3 | 3 | .0627 | -.0191 to .1456 |
| Student t | 1 | 1 | 3 | .0086 | -.0009 to .0176 |

Intervals use 20,000 paired station resamples within missions. These estimates share photographs and model choices. They are not independent replications. For the forced spatial model, all-alternative pair loss was 0.961 bits versus 1 for equal odds. Its gain was .019 bits on 48 original held-out simulation sweeps and -.028 on the stressed versions of those same sweeps. The bounded model gave .009 and -.074 bits respectively.

The original untempered Gaussian assigned extreme probabilities and lost 805.8 bits per Apollo panorama. Ordinary simulation calibration reduced this to 3.383 bits, close to the uniform loss of 3.381. That large reduction mainly reflects tempering. The forced spatial model with robust calibration reached 3.317 bits.

## Can this improve skyline recognition?

| Method | Apollo 15 | Apollo 16 | Apollo 17 | Total | Bits |
|---|---:|---:|---:|---:|---:|
| Masked pivot | 11 | 15 | 20 | 46/52 | .9932 |
| Robust spatial fusion, zero weight | 11 | 15 | 20 | 46/52 | .9932 |
| Forced spatial signal, unit fusion weight | 11 | 15 | 20 | 46/52 | .9953 |
| Original-only fit, robust fusion | 10 | 15 | 20 | 45/52 | .9968 |
| Original nominal unit fusion | 10 | 15 | 20 | 45/52 | 1.2071 |

The full [predictions](predictions.csv) include ties, all controls and reversed terrain. The earlier 48/52 cross-panorama bundle was outside this within-panorama experiment.

## Does the sign of relief matter?

The frozen reflected-map control rotates the map horizontally by 180 degrees. It reduced the forced spatial gain from .0645 to .0047 bits. In a separate post-freeze diagnostic we inverted elevation signs at the same locations. We decomposed the log scores into a sign-sensitive half-difference and a sign-insensitive half-sum, then normalized each separately.

For the forced spatial model, the sign-sensitive score gained .0102 bits and the sign-insensitive score gained .0548. The actual map beat its height-inverted counterpart by .0239 bits (95% interval -.0336 to .0844). The components need not add after normalization. This weakens an interpretation based on identifying signed topography. Sign-insensitive scores can depend on real roughness, generic preference for small template magnitudes or image-dependent projection. The diagnostic cannot distinguish those explanations. [Polarity results](polarity_summary.csv).

## Training, calibration and replay

[Methods and limitations](methods.md). We fit residual parameters on simulation blocks 0 and 2, selected score scales on 4 and 6 and evaluated 1, 3, 5 and 7 plus Apollo. The first run stopped on Apollo 17 panorama 16 before writing the results. A [separate fix](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/bbc39bf) uses the equivalent left Gram eigendecomposition if the singular value decomposition fails. The precision and log determinant agreed with direct calculations within 1e-11 in the affected case. We reran all splits with the original configuration and scoring rules.

Run `python replay.py` from robust_evidence/ with Python 3.11+ and NumPy 2. This refits the model on simulation, verifies frozen settings, replays the test, compares against the previous Gaussian and pivot scores, checks the selected alternatives and reproduces the supplementary polarity test. Earlier ray and camera caches are generated as needed.
