# Can a change in image agreement identify the correct lunar station?

The frozen counterfactual score preserved every Apollo station choice, including all six errors. It identified 73 of 144 simulated panoramas, compared with 75 for the baseline. I would retain the independent pivot model on Apollo. The experiment shows why predicting a change in image agreement can be easier than identifying the correct site.

[Protocol](plan.md) · [Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/21fc765) · [Methods and replay](methods.md) · [Calibration](config.json) · [Station metrics](station_metrics.csv) · [Forecast metrics](forecast_metrics.csv)

## Frozen results

For each station, we compared a refined observer position with the nominal center on the same two withheld photographs. The model used six fitting frames to predict which of two competing stations would benefit more. We then asked how well the observed winner supported each possible station identity. The station score uses all candidate pairs. Labels select the strongest wrong baseline hypothesis only for reporting.

| Model | Simulation /144 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 75 | 11 | 15 | 20 | 46 | .6884 | .1967 |
| Counterfactual likelihood ratio | 73 | 11 | 15 | 20 | 46 | .6857 | .1950 |
| Symmetric pair features | 71 | 11 | 15 | 20 | 46 | .6979 | .1996 |
| Constant win probability | 74 | 11 | 15 | 20 | 46 | .6913 | .1979 |
| Raw predictive gain | 72 | 11 | 14 | 20 | 45 | .6939 | .1976 |
| Symmetric selection of raw gain | 73 | 11 | 14 | 20 | 45 | .6949 | .1997 |
| Reverse observed winners | 76 | 10 | 15 | 20 | 45 | .7030 | .2087 |

The last two columns are Apollo scores. Lower is better. On simulation the primary method corrected three errors, introduced five and changed four wrong answers to other wrong answers. The 95% descriptive station-bootstrap interval for the accuracy change was −4.86 to +2.08 percentage points. On Apollo, mean top-choice confidence rose from .899 to .902. The equal-station log-loss change was −.0044 with an interval of −.0205 to +.0098. There is little evidence of a reliable gain. Identical decisions on this sample do not establish equivalence elsewhere.

## Forecasting the sign of the change

The primary forecast comparison uses the true site versus the strongest wrong baseline candidate. The event is that refinement improves the true site's held-out score more than the rival's. A single panorama supplies four correlated comparisons.

| Forecast | Simulation log loss | Apollo log loss | Apollo Brier | Apollo sign accuracy |
|---|---:|---:|---:|---:|
| Constant calibration prevalence | .6881 | .7083 | .2576 | 45.2% |
| Role-blind control | .6707 | .7491 | .2683 | 56.7% |
| Symmetric features | .6859 | .7349 | .2696 | 47.6% |
| Full ordered pair | .6668 | .7587 | .2699 | 57.7% |

The event occurred on 55.0% of held-out simulation splits and 45.2% of Apollo splits. The full model predicted a mean probability of 51.8% on Apollo. It guessed the sign more often than the constant forecast but its probability errors incurred greater loss. The equal-station change in log loss versus constant was −.0213 in simulation (95% interval −.0473 to +.0035) and +.0636 on Apollo (−.0117 to +.1372).

**The role-blind control is the important comparison.** Its forecast of which image match improves stays identical under either possible station identity. Its likelihood ratio is exactly one for every pair. Yet it predicts the winner almost as often as the full model. The full ratio itself favored the correct identity in only 99 of 208 Apollo split comparisons against the strongest wrong site. See the [pair diagnostics](pair_metrics.csv) for nearby and full-list comparisons.

## What happened to the six Apollo errors?

In a [post-evaluation check](rivals.csv), the four-fold mean log ratio favored the true site in 29/52 panoramas. Relative to the original strongest wrong site, the final score narrowed three error margins and widened three. The closest original error, Apollo 17 group 0, moved from −.592 to −.706 logit units. The most confident error, Apollo 17 group 16, remained over 21 logit units behind. None crossed the decision boundary.

These measurements reuse the [three-way rendering archive](../threeway/README.md) on the [dense simulation benchmark](../neighborhoods/README.md) and the same 52 fiducial-masked Apollo panoramas at 31 stations. We calibrated only on six simulation regions and froze before applying this new estimator to the other six regions and the three missions. Earlier studies examined these test sets. The comparisons are paired changes to a model on recorded observations. They do not identify a physical causal effect of moving the camera.

[All Apollo decisions](apollo.csv) · [All simulated decisions](simulation.csv) · [Changed predictions](changes.csv) · [Apollo split forecasts](apollo_pairs.csv) · [Simulation split forecasts](simulation_pairs.csv)
