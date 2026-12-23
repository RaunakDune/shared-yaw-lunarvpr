# Do two independent position fits tell us when to trust a third view?

Agreement and uncertainty helped predict position error in simulation. They did not improve station recognition. The frozen rule retained 75/144 correct on held-out synthetic panoramas and fell from 46/52 to 45/52 on masked Apollo film. I would keep the independent pivot result for Apollo.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/d3ab201) · [Protocol](plan.md) · [Calibration](config.json) · [Methods and replay](methods.md) · [All metrics](metrics.csv) · [Apollo decisions](apollo.csv) · [Simulation decisions](simulation.csv)

## Frozen station comparison

Each panorama provides two independent three-frame fits and two held-out frames. Four rotations of this partition score each photograph once. The estimator combines the two positions, predicts the withheld interior appearance and compares it with the same prediction at the station center. Accepted improvements or penalties modify the station score. Rejections leave the baseline contribution unchanged. All queries receive a station decision.

| Correction | Sim /144 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 75 | 11 | 15 | 20 | 46 | .6884 | .1967 |
| Every fit | 72 | 11 | 14 | 20 | 45 | .6939 | .1976 |
| Agreement and uncertainty | 75 | 10 | 15 | 20 | 45 | .6948 | .2010 |
| Agreement alone | 74 | 11 | 15 | 20 | 46 | .6894 | .1922 |
| Uncertainty alone | 75 | 11 | 14 | 20 | 45 | .6944 | .2028 |
| Weight by estimated reliability | 75 | 10 | 15 | 20 | 45 | .6977 | .2024 |
| Rejected fits only | 74 | 11 | 15 | 20 | 46 | .6871 | .1946 |

The probability scores cover Apollo. Each row uses its simulation-calibrated weight. The primary selective and every-fit rows both used 4. Selective refinement recovered four simulation errors introduced by the ungated correction and lost one correct result relative to it. Relative to the baseline, two incorrect synthetic choices changed to other incorrect stations. On Apollo the primary method lost one correct decision and fixed none. Weighting all 31 stations equally gives 89.25% versus 90.32% for pivot, a change of −1.08 percentage points with a descriptive 95% interval of −3.23 to 0 points.

## Does the reliability estimate work?

The target is the probability that the combined displacement lies within 5 m of the true camera position **conditional on the candidate station being correct**. The model was fitted on six simulation regions. On the six reserved regions its Brier score for this event was .1204, compared with .1428 for a constant forecast at calibration prevalence. It was optimistic overall, predicting 22.9% success when 16.8% of estimates were within 5 m.

| Held-out simulation at the true station | Accepted | Rejected |
|---|---:|---:|
| Splits | 136 | 440 |
| Mean predicted probability | 43.1% | 16.7% |
| Actual fraction within 5 m | 38.2% | 10.2% |
| Mean error at nominal center | 10.51 m | 11.43 m |
| Mean error after fitting | 8.27 m | 11.38 m |
| Mean gain on withheld photographs | .0273 | .0113 |

Across all 576 splits, using the station center whenever a fit was rejected reduced mean error from 11.21 to 10.68 m. Using every fit gave 10.65 m. Thus selection identified an easier subset but did not outperform universal refinement on mean position error. These are repeated splits from 144 panoramas, not 576 independent trials. [Reliability results](reliability.csv) and [probability bins](bins.csv) give the underlying numbers.

## Why did Apollo recognition fail?

There are no precise camera-center labels on the film. At the labeled stations the gate accepted 52 of 208 splits, with at least one acceptance for 32 of 52 panoramas. The accepted splits improved held-out appearance by .0313 on average, compared with .0228 on rejected splits. The evidence was also favorable to nearby wrong sites.

In an [exploratory comparison](rivals.csv), the strongest wrong pivot candidate passed 53 of 208 splits. After gating, its mean score increment before weighting was .0101 versus .0078 for the true candidate. Reliability conditional on a correct station is a different prediction problem from deciding which station is correct.

The only new error was Apollo 15 group 4. The pivot score favored station 7 over station 8 by .203 logit units. Station 7 passed twice and station 8 passed all four times. The resulting corrections were +.189 and +.416, enough to reverse the order. The accepted subsets differed even though the two sites are only about 80 m apart.

After the frozen comparison, we [required both stations to pass on the same split](common.csv). With the original weight and a posterior-weighted projection of pairwise corrections, this retained every baseline decision on both datasets. Only 9/52 Apollo and 22/144 synthetic queries had any shared accepted split between the correct site and strongest wrong baseline site. This check avoided the error by sharply limiting opportunities to change the ranking. It supplies no evidence of an accuracy gain.

The next useful target is whether a correction improves the margin against a plausible rival on the same photographs. The current reliability target alone does not answer that question.
