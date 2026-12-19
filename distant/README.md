# Can distant skyline landmarks identify a lunar station?

The visibility-weighted ridge score corrected none of the six errors from independent pivot localization and introduced one on Apollo 16. The model assigned a little more confidence to its predictions on average while both probability scores worsened. I would keep the independent pivot model for isolated panoramas.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/d6f44d9) · [Protocol](plan.md) · [Calibration](config.json) · [Metrics](metrics.csv) · [Apollo predictions](apollo.csv) · [Simulation predictions](simulation.csv)

## Results

Each query uses a single panorama. There is no image retrieval across panoramas, graph context, mission-wide visual vocabulary or neighboring observation. Candidate stations come from the known mission. The 52 Apollo panoramas cover 31 stations and use the [fiducial-masked observations](../marginal/methods.md). We kept all queries. No method had a top-score tie.

| Method | Sim /48 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot | 47 | 11 | 15 | 20 | 46 | .688 | .197 |
| Pivot + distant visible shapes | 47 | 11 | 14 | 20 | 45 | .731 | .214 |
| Pivot + all shapes | 47 | 10 | 15 | 20 | 45 | .735 | .214 |
| Binary visibility | 47 | 10 | 14 | 20 | 44 | .731 | .213 |
| Visibility shifted 90° | 46 | 10 | 14 | 20 | 44 | .711 | .218 |
| Map and visibility rotated 90° | 47 | 11 | 14 | 20 | 45 | .722 | .203 |
| Beyond 3 km | 47 | 11 | 14 | 20 | 45 | .741 | .213 |
| Beyond 5 km | 47 | 11 | 14 | 20 | 45 | .747 | .219 |
| Complement of visibility | 46 | 10 | 15 | 20 | 45 | .737 | .216 |
| Shape score using pivot poses | 20 | 9 | 5 | 18 | 32 | 1.506 | .637 |
| Free heading, distant | 4 | 1 | 2 | 5 | 8 | 2.263 | .889 |
| Free heading, all ranges | 13 | 3 | 1 | 7 | 11 | 2.182 | .856 |

Probability scores are for Apollo. With equal station weights the primary comparison was 89.25% versus 90.32% for pivot. This equals expected accuracy when drawing one panorama uniformly from each station because no predictions depend on the other draws. The paired difference was −1.08 percentage points, with a descriptive 95% interval of −3.23 to 0 from 20,000 station resamples within missions. The same comparison against all shapes was 0 points with an interval of −3.23 to +3.23. The rotated control matched the visible model's count. These data give little evidence for an advantage specific to the proposed visibility model.

## What the model measures

For each of five observer positions per station we use the [terrain bank](../metric/README.md) at 720 bearings. Let H be the final regional skyline and B the maximum elevation angle of intervening terrain through the range cutoff, including the local terrain model. A distant feature must clear that foreground. Its weight is

    V = 1 − exp(−max(0, H − B) / 0.25°).

The first sampled distances at or beyond 1, 3 and 5 km were 1.112, 3.271 and 5.196 km for Apollo and 1.128, 3.122 and 5.586 km for simulation. This is a soft clearance rule. The archive retains running maxima, so hidden landmarks and their individual heights cannot be recovered. The local and regional maps can differ at their join. The weights are not calibrated probabilities of seeing a particular peak.

For each candidate pivot pose, we project observed sky boundaries into a circular elevation profile. At 2°, 5° and 10° on either side of a bearing, we measure the signed drop from the center to each shoulder. Drops of the same sign identify a summit or notch. Define prominence p as the smaller absolute drop, zero elsewhere. Weight each feature by V, the weakest observed support at the three bearings and p/(p + 0.35°). Repeated observations of the same bearing have capped support.

Let e² be the mean squared discrepancy between the two observed drops and their predicted values. The additive score is

    S = Σ w [1/(1 + e²/(0.30°)²) − 0.5] / (12 + Σ w).

We add 8S to the simulation-scaled pivot logits before maximizing over observer offsets. The unrestricted model sets V to one. The complement includes low-clearance features at any range. The shape-only diagnostic still uses terrain-fitted camera orientations. Its 32 correct decisions cannot be attributed to independent landmark recognition.

For a separate test, the free-heading model obtains rotations solely from feature tracks inside the panorama. It fits a horizon plane, computes signed prominence on observed and map profiles, and maximizes regularized normalized circular correlation over 720 headings shared across scales within each connected component. It averages component scores by observed coverage and selects the strongest offset per station. No pivot station score or map-conditioned camera rotation enters this test.

## Where the model failed

In Apollo 16 group 5, the true station (index 9) fell from probability .548 to .207. Station 6 rose from .118 to .295. Both scores fell before normalization. The correct station lost 2.55 logit units and its rival lost 0.66. The weighted support at their chosen offsets was 39.7 and 15.7 respectively. The shrinkage toward zero can protect a weakly supported rival when the observed shape fits poorly. This single example cannot establish the cause. Across Apollo, only one panorama had zero distant support at the true station's pivot-selected offset.

In an exploratory check we permuted station identities within mission 50,000 times, keeping repeated observations of each station together. For free heading, random relabeling averaged about five correct Apollo panoramas. The fraction meeting or exceeding the observed count was .100 for distant features and .012 for all ranges. These unadjusted tests assume exchangeable station identities and were added after scoring. They suggest some information survives in the full skyline. Restricting recognition to distant extrema did not improve it.

## Calibration, independence and replay

The existing pivot coefficient 1.463984 came from simulation. On even simulation regions 0, 2, 4 and 6 the two additive models both selected weight 8 by log loss. Free-heading inverse temperatures were 4 for distant shapes and 16 for all ranges. The nearest calibration station to any odd-region test site was 224.7 km away. For Apollo 15, 16 and 17 the minima were 1,249.0, 1,603.7 and 645.3 km. No Apollo outcomes entered calibration. The simulated tracks use synthetic geometry and the Apollo tracks come from film. The missions have been studied before. This is a closed-set evaluation with known grouping and a map for each candidate, without an unseen mission or continuous global search.

Use Python 3.11 or later, NumPy and one BLAS thread from this folder.

    python -B replay.py
    python -B audit_far.py
    python -B diagnose.py

The frozen script's combined Apollo batch cannot concatenate nine and eleven candidate columns. The replay wrapper calls the frozen evaluator separately per mission. Only after scoring does it pad the stored Apollo 15 probabilities with zeros and raw scores with NaNs. The audit verifies independent decisions and confidences against the prior geographical study. To repeat calibration run `python -B far.py train` in a separate copy without freeze.sha256. The NPZ files store the panorama keys, labels, pivot logits U, shape terms Z, support B and station probabilities. Z and B follow the mode order in far.py followed by the two free-heading models, whose B slots are unused.
