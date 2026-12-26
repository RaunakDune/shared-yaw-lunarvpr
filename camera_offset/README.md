# Does the camera's offset explain why Apollo rotations do not close?

The [last study](../uncertain_motion/README.md) found that image rotations around complete Apollo panoramas exceed a full turn by 24 to 51 degrees. Two causes were open. A camera on the astronaut's chest sits in front of the axis he turns about, and the focal length could be wrong. Here the offset is estimated together with the rotations, and the focal length is measured from the crosses on the film. The model, settings, film rule and protocol were [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/821699c) before any test scene was rendered and before any Apollo 11, 12 or 14 panorama was processed.

- **Turns.** Both causes contribute. With both corrected, seven complete turns on new film exceed 360 degrees by a median of 1.8 degrees instead of 41.6.
- **Polar recognition.** The trajectory filter does not beat the earlier soft solver, which joins the views of a sweep with a fixed penalty, at 80 S. It identified 175/288 against 184/288 when the camera moves off its axis.
- **Apollo recognition.** On the known, masked Apollo 15 to 17 panoramas the filter identified 45/52 against 40/52 for the soft solver. This film prompted the study, so the gain needs a test on other film.

## Complete turns

![Turn beyond 360 degrees by focal length and link model](rings.svg)

| Median excess turn, degrees | New film, 7 turns | Known film, 25 turns |
|---|---:|---:|
| Focal length of earlier studies, rotation only | 41.6 | 29.9 |
| Focal length of earlier studies, with camera offset | 27.4 | 18.9 |
| Measured focal length, rotation only | 24.1 | 12.5 |
| Measured focal length, with camera offset | 1.8 | 3.4 |

At the measured focal length the offset model came closer to a full turn in all seven new panoramas (exact Wilcoxon p = 0.016), which meets the rule in the [plan](plan.md). The new film has 20 panoramas, and only these seven have links all the way around: one from Apollo 11, five from Apollo 12 and one from Apollo 14. The link that closes a turn is never used to estimate the offset. No map or station enters the calculation. The known film has 25 turns here and had 14 in the last study because a walk may now step over a frame. ([Turns](rings.csv))

The fitted offsets on new film are 0.23 to 0.44 of the camera's height, or about 0.3 to 0.75 m for a camera 1.35 to 1.7 m above the ground. Two of the seven turns still exceed 360 degrees by 13 and 14 degrees, and we have not found the reason. One Apollo 15 panorama falls 62 to 88 degrees short with every method, probably because of a false match.

## Focal length of the film frames

The camera's glass plate has crosses 10 mm apart, and the lens data sheet gives a focal length of 61.1 mm. On frames without a raw-scan calibration the crosses imply about 595 pixels. The main results of earlier studies used 561.7, which is 6% shorter. This affects 831 of the 1,184 Apollo 15 to 17 photographs. For the other 353 the change is from 568.9 to 579.3 pixels. ([Values by film magazine](focal.csv))

With the measured focal length, the soft skyline score identified 40/52 masked panoramas against 37/52 before. Three decisions were corrected and none broken, and log loss fell by 0.390 bits (95% interval 0.135 to 0.692). The main Apollo results have since been [repeated](../measured_focal/README.md) with a measured value.

## Recognition

The polar test has 96 new stations in twelve regions at 80 S, with the Sun at 0.15, 0.45 and 0.85 degrees. Each scene was rendered from a fixed eye and from a camera 0.2 to 0.9 m off the turning axis. In each arm 71 of the 288 sweeps had no usable skyline and count as failures. All methods use the same six scoring views and were fitted on the same new simulation, apart from the archived row.

| Method | Polar, moving camera /288 | Bits | Polar, fixed camera /288 | Bits | Masked Apollo /52 | Bits | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Filter, links with offset | 175 | 1.572 | 178 | 1.508 | 45 | 0.809 | .241 |
| Filter, rotation-only links | 128 | 2.361 | 181 | 1.516 | 40 | 1.323 | .400 |
| Filter, no links | 171 | 1.541 | 169 | 1.532 | 39 | 1.777 | .366 |
| Soft solver, links with offset | 184 | 1.413 | 180 | 1.375 | 40 | 2.338 | .380 |
| Soft solver, rotation-only links | 185 | 1.436 | 180 | 1.375 | 40 | 2.375 | .390 |
| Soft skyline score, no links | 181 | 1.476 | 181 | 1.450 | 40 | 2.392 | .388 |
| Soft solver, archived settings | 171 | 1.567 | 179 | 1.437 | 40 | 1.853 | .395 |
| Filter, exact rotations | 178 | 1.535 | 178 | 1.492 | | | |
| Soft solver, exact rotations | 184 | 1.410 | 180 | 1.374 | | | |

Apollo columns use the measured focal length. The primary comparisons are for the filter that uses links with offset, with 95% intervals from resampled stations.

| Reference | Test | Accuracy, points | Log loss, bits | Corrected / broken | Supported |
|---|---|---:|---:|---:|---|
| Filter, rotation-only links | Polar, moving camera | +16.3 (+10.8 to +22.2) | -0.789 (-1.033 to -0.552) | 49 / 2 | yes |
| Soft solver, links with offset | Polar, moving camera | -3.1 (-7.3 to +0.7) | +0.159 (+0.039 to +0.310) | 5 / 14 | no |
| Filter, rotation-only links | Apollo replay | +9.6 (-1.9 to +20.4) | -0.513 (-0.873 to -0.105) | 7 / 2 | yes |
| Soft solver, links with offset | Apollo replay | +9.6 (+2.0 to +18.8) | -1.529 (-2.758 to -0.489) | 5 / 0 | yes |

In the polar test, modeling the offset removes the damage that rotation-only links do to the filter. The filter still loses to the soft solver there, and most of the loss comes from sweeps with one or two usable skylines (79/116 against 86/116). With three or more it identified 96/101 against 98/101. Even exact rotations raised the soft solver only from 181 to 184, so camera motion has little to add to these skylines.

On Apollo the gain needs both corrections. At the old focal length the filter and the soft solver both identified 37/52. By mission the filter identified 11/14, 13/16 and 21/22 at the measured focal length, against 11, 9 and 20 for the soft solver. These sweeps use six scoring views, so the counts are not comparable with earlier studies that used whole panoramas. ([Summary](summary.csv), [paired intervals](paired.csv))

## Checks made after the test

**Do the Apollo links now carry information?** Adding rotation-only links lowered the filter's log evidence at the true station by a median of 5.1 nats. Links with the offset raised it by 9.9 nats, and the true station gained more than every other candidate in 38 of 52 panoramas. Reversing these links reduced the filter from 45 to 36 correct. In the last study, reversal had cost nothing on Apollo. ([Output](posthoc.txt))

**Film scale.** Apollo 14 scans come in two scales, with crosses about 94.6 or 97.8 pixels apart, because some scans include more of the film's border. The frozen rule gave that magazine one value in between. When every frame with clear crosses takes its own scale, eight new panoramas have complete turns. Their median excess is 4.2 degrees with the offset (0.0 to 14.9) and 25.0 without it, and the offset is closer in all eight. ([Output](posthoc_rings.txt))

**Numerical search.** A finer orientation grid changed one Apollo decision and gave 46/52.

**Confidence.** The filter was more than 99% sure of 60 polar sweeps in the moving arm and 21 Apollo panoramas, with no errors. The [overconfidence](../uncertain_motion/README.md#overconfidence) of the last study did not recur.

## Limits

- The new film gives seven complete turns, five of them from one mission.
- Apollo 15 to 17 have been used in many studies here. Their rings led to this model, although no station result with the new links or focal length was seen before the freeze.
- The focal length comes from a data sheet and not from the calibration of each flown lens. The principal point is assumed to be at the image center.
- The range of simulated offsets is an assumption. Without tuning, it produced rotation-only excess turns of 1 to 59 degrees on the test scenes.
- One fitted tolerance of the filter, 0.8 degrees of tilt, lies at the edge of its search grid. The next lower value scored almost the same.
- The renderer of earlier motion studies rounded terrain heights to 12.5 cm where camera rays meet the ground. It is corrected here, and earlier simulations were not repeated.

## Next step

The measured focal length should be applied to the main Apollo results in this repository, because the correction is independent of any station label and changed decisions here. After that, the filter needs a recognition test on Apollo panoramas or other lunar film that no study here has scored.

Files: [plan](plan.md), [methods](methods.md), [predictions](predictions.csv), [audit](audit.txt), [ring output](rings.txt), [code](offset.py).
