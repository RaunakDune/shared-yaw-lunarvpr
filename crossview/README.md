# Can a camera position fitted on four views predict the next four?

Fitting an observer offset improved held-out image agreement at the true Apollo station. It also improved the fit of competing stations. Continuous refinement scored 44/52, the same count as the coarse offset grid. The independent pivot baseline identified 46/52. I would keep the pivot result for station selection.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/930831f) · [Protocol](plan.md) · [Model and replay](methods.md) · [Calibration](config.json) · [All metrics](metrics.csv) · [Apollo decisions](apollo.csv) · [Simulation decisions](simulation.csv)

## Frozen comparison

We used six simulation regions to calibrate the contribution of predicted interior appearance, then tested on six other regions and the 52 fiducial-masked Apollo panoramas. At each candidate we estimated an east/north offset and solar weights from four frames, scored the other four at that offset, and swapped roles. We used both alternating frames and contiguous halves. The primary fit used a separate skyline orientation for each photograph. The existing all-frame baseline contributes to the combined station decision.

| Model | Simulation /144 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skyline or pivot baseline | 75 | 11 | 15 | 20 | 46 | .6884 | .1967 |
| Fixed center, equal weight | 72 | 12 | 14 | 20 | 46 | .8074 | .2313 |
| 25-position grid | 74 | 12 | 13 | 19 | 44 | .7413 | .2178 |
| Continuous position | 71 | 12 | 13 | 19 | 44 | .7438 | .2253 |
| Fixed center, separately calibrated | 75 | 11 | 15 | 20 | 46 | .7009 | .2015 |
| Continuous, shared camera poses | 75 | 12 | 14 | 19 | 45 | .6922 | .2012 |

Probability scores are for Apollo. The simulation baseline uses a noisy horizon search. The Apollo baseline uses the archived pivot model. The shared-pose control uses full-panorama rotations and starts at the original pivot offset on Apollo, so its camera hypotheses can share information between folds. The matched center, grid and continuous rows use the same simulation-fitted multiplier of 16. The separately fitted center uses 4.

Continuous position corrected Apollo 15 group 6 and introduced errors in Apollo 16 groups 4 and 8 and Apollo 17 group 1. Equal weighting across the 31 stations reduced accuracy from 90.32% to 83.33%. The descriptive paired 95% interval for the change was −16.67 to +1.08 percentage points. The missions have been evaluated in previous studies.

## Predictive agreement versus station discrimination

The next values isolate the interior score, averaged over folds and queries. Higher scores mean better agreement. The margin subtracts the strongest wrong station's score from the true station's score. A negative mean indicates that competitors remain a problem.

| Quantity | Fixed center | Grid | Continuous |
|---|---:|---:|---:|
| Simulated held-out score at true site | .1128 | .1358 | .1380 |
| Simulated margin | −.0360 | −.0218 | −.0207 |
| Simulation correct from interior scores alone | 34/144 | 43/144 | 45/144 |
| Apollo held-out score at true site | .0404 | .0864 | .0828 |
| Apollo margin | −.1013 | −.0676 | −.0748 |
| Apollo correct from interior scores alone | 6/52 | 10/52 | 7/52 |

On Apollo the continuous score improved by .0424 over the center at the true site and by .0159 at the strongest rival. The station-weighted true-site improvement was .0425, with a descriptive 95% interval of .0246 to .0607. The gain persisted for contiguous halves (+.0376) and alternating frames (+.0471). Nearby viewpoints can still overlap. The additional change from grid to continuous was −.0036 at the true site, with a station-weighted interval of −.0106 to +.0037. Most of the predictive benefit came from allowing a position search.

The [per-fold archive](positions.csv) records the fitting and withheld evidence and displacement at the labeled candidate. [Prediction metrics](prediction.csv) include both split types and both camera protocols.

## Was the location more accurate?

Ground truth is available in simulation. Mean error was 11.21 m for the nominal center, 11.64 m for the grid and 11.43 m for continuous refinement. The station-bootstrap interval for continuous minus center was −0.52 to +0.95 m. The share within 5 m rose from 10.4% to 21.5%, but larger misses offset that gain. With full-panorama rotations, mean error fell to 10.40 m.

Independent fits on opposite halves disagreed by 8.31 m on average in simulation and 12.08 m on Apollo. The Apollo labels identify stations without exact frame-level camera centers. Better image agreement alone cannot establish better geographic accuracy.

In an [exploratory consistency check](agreement.csv), the two positions were within 5 m for 110 of 288 held-out simulation split pairs. In that subset the fitted error averaged 10.39 m versus 11.48 m at the center. For the other 178 pairs the fitted error averaged 12.08 m versus 11.04 m. On Apollo only 23 of 104 pairs met this threshold. These are repeated observations of the same panoramas, grouped using the labeled candidate. No station decisions were changed by this diagnostic.

A follow-up could test whether agreement measured independently at every candidate predicts when to trust the offset. It would need a simulation-calibrated rule and a third set of views for scoring, since checking agreement already consumes both halves.
