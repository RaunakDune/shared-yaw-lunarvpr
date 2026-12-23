# Distance-conditioned recognition in dense lunar neighborhoods

The distance-conditioned correction identified 75 of 144 held-out simulated panoramas and 46 of 52 masked Apollo panoramas. A single correction shared across distances scored 77 and 46. The distance-specific model changed no Apollo decisions. I would retain independent pivot localization for these photographs.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/473285a) Â· [Protocol](plan.md) Â· [Methods and replay](methods.md) Â· [Source terrain](sources.csv) Â· [Fitted coefficients](config.json) Â· [Metrics](metrics.csv) Â· [Distance bands](bands.csv)

## Dense benchmark

We built 12 neighborhoods from non-Apollo LROC stereo terrain models at 2â€“5 m sampling. Each has 12 candidate stations, 80â€“1,112 m apart, and two synthetic panoramas per station with different solar geometry and position offsets. The 288 panoramas contain 2,304 views. Calibration and evaluation each use six entire regions. Map and query terrain share real underlying topography and receive independent elevation perturbations.

The [earlier simulation](../discriminate/README.md) had no distinct candidate sites within 2.5 km. It produced a 48/48 result. The dense study changes the imagery, terrain sampling, candidate spacing and initial camera estimator. The difference in accuracy cannot be assigned solely to spacing.

## Frozen evaluation

The synthetic baseline searches heading against a measured-horizon simulation. Apollo uses the existing independent pivot model, film masks and local NAC rendering scores. The learned correction uses candidate-to-candidate map distances and interior appearance. It receives no query coordinates. We fit three sets of coefficients for 0â€“175, 175â€“450 and 450â€“1,200 m alternatives. A shared fit uses one set on the same training pairs.

| Dataset and model | Correct | Accuracy | Log loss | Brier | Mean station error |
|---|---:|---:|---:|---:|---:|
| Simulation baseline | 75/144 | 52.1% | 1.6062 | .6129 | 257.5 m |
| Simulation, shared | 77/144 | 53.5% | 1.5881 | .6102 | 247.6 m |
| Simulation, distance-conditioned | 75/144 | 52.1% | 1.6003 | .6110 | 253.1 m |
| Apollo baseline | 46/52 | 88.5% | .6884 | .1967 | 139.0 m |
| Apollo, shared | 46/52 | 88.5% | .6884 | .1955 | 139.0 m |
| Apollo, distance-conditioned | 46/52 | 88.5% | .6911 | .1981 | 139.0 m |

Mean station error measures distance between predicted and labeled candidate centers. It excludes the within-station observer offset. The distance-specific fit changed two incorrect simulation choices to other incorrect stations. It lost two correct choices relative to the shared fit. The paired difference was âˆ’1.39 percentage points, with a descriptive station bootstrap interval of âˆ’3.47 to 0 points. The equal Apollo choices yield a zero-width empirical interval. That does not establish equivalence on new sites.

| Test region | Height SD across window | Baseline /24 | Shared /24 | Distance /24 |
|---|---:|---:|---:|---:|
| ALDROVANDI | 47.8 m | 18 | 18 | 18 |
| ANDERSON01 | 43.4 m | 14 | 14 | 14 |
| ARISTARCH10 | 243.4 m | 21 | 22 | 21 |
| BERESHEET1 | 8.0 m | 2 | 2 | 2 |
| CHANGE3 | 18.7 m | 10 | 10 | 10 |
| CHANGE4 | 6.5 m | 10 | 11 | 10 |

The nearest band contained 72 comparisons in the held-out simulations, all at 80 m. The distance model won 50 and the baseline won 49. The top-one result did not improve. Reversing the distance bands gave slightly better simulation log loss (1.5974) than using the intended bands (1.6003). The score changes provide little evidence of a useful distance-specific relation.

On [Apollo](apollo.csv), each model identified 11/14 on Apollo 15, 15/16 on Apollo 16 and 20/22 on Apollo 17. Equal weighting across 31 stations gave 90.32%. Four errors involved sites 80â€“245 m apart, including two observations of the same Apollo 15 station. The two longer errors were about 2.52 and 4.11 km. No direct pair correction was fitted at those distances. All missions have appeared in earlier studies. This is a frozen transfer test on known candidate sets.

## Exploratory control with known camera geometry

After evaluation we isolated the interior rendering score on the same 144 held-out simulations. We used the earlier marginal statistic F(16) âˆ’ 0.5 F_reflected(16), with no added skyline logits or distance calibration. Estimated attitude still uses the candidate's inferred horizon heading. For known attitude we supplied the simulated rotations for all candidates. For known offset we applied the same true within-station displacement to every candidate, preserving their relative spacing. No candidate was told the station identity.

| Attitude | Observer position | Correct /144 | Reflected control /144 |
|---|---|---:|---:|
| Estimated | Station center | 35 | 11 |
| Known | Station center | 42 | 15 |
| Estimated | Known offset | 64 | 9 |
| Known | Known offset | 91 | 10 |

Supplying the displacement raised the count by 29 with estimated attitude and by 49 with known attitude. Supplying attitude alone raised it by seven. The two effects interact. These results concern a simulator with shared rendering assumptions and privileged geometry. They do not establish a gain on film. A preliminary offset-only run reused a solar angle as the heading. The final rerun reconstructs and asserts the camera angles against the saved poses and reproduces the original masks and image previews.

The next experiment should test whether the displacement can be inferred from the photographs. A useful control would estimate a shared continuous horizontal offset from some frames, then score interior alignment on different frames. This would measure whether better agreement survives outside the images used to fit the position.

[Per-region diagnostic](diagnostic.csv) Â· [Synthetic decisions](test.csv) Â· [Camera control code](oracle.py)
