# Can uncertain camera motion help recognize a station?

The [previous trajectory model](../trajectory/README.md) treated image rotations as exact and dropped masked Apollo recognition from 36/52 to 9/52. Here each rotation has a distribution, the errors of one sweep share a drift term, and both links and skylines can be bad. We fitted everything on simulation and [froze the code, settings and protocol](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/216623a) before rendering the polar test or scoring Apollo.

The new filter did not beat the earlier soft solver on either test. It recovered most of the Apollo decisions lost by the exact-rotation model. A check made after the test found that the Apollo image rotations are 7 to 14% too large in all 14 panoramas where the image links complete a full turn.

## Frozen test

The polar test has 96 new stations in twelve regions at 83 S, with the Sun at 0.15, 0.45 and 0.85 degrees. Each scene was rendered from a fixed eye and from an eye that swings around the observer's body. In each arm 74 of the 288 sweeps had no usable skyline and count as failures. All rows use the same six views. Refitted rows were tuned on the same new simulation as the filter, and archived rows keep the settings of the earlier studies.

| Method, visual links | Polar, moving eye /288 | Bits | Brier | Polar, fixed eye /288 | Bits | Masked Apollo /52 | Bits | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| New filter | 172 | 1.771 | .437 | 179 | 1.632 | 35 | 2.844 | .510 |
| Previous soft solver, refitted | 176 | 1.463 | .441 | 176 | 1.477 | 37 | 2.194 | .446 |
| Previous soft solver, archived | 175 | 1.465 | .442 | 173 | 1.491 | 36 | 2.129 | .447 |
| Skyline only, archived | 178 | 1.537 | .461 | 173 | 1.552 | 37 | 2.121 | .439 |
| New filter without links, own fit | 173 | 1.518 | .434 | 171 | 1.551 | 35 | 2.377 | .535 |
| Exact links, archived | 147 | 2.205 | .667 | 163 | 2.006 | 9 | 3.565 | .913 |

The primary comparison is the filter against the refitted soft solver. In the moving-eye arm accuracy changed by -1.4 percentage points (95% interval -5.9 to +3.5) and log loss by +0.308 bits (-0.061 to +0.740). The filter corrected 12 decisions and broke 16. On Apollo the changes were -3.8 points (-17.0 to +8.5) and +0.650 bits (-0.921 to +2.343), with 6 corrected and 8 broken. By the rule set in the [plan](plan.md), neither test supports the filter. In development it had looked better, with 0.781 bits on the calibration blocks against 0.834 for the refitted soft solver.

Better rotations helped the filter on the moving-eye arm. Adding the simulated gyro gave 184/288 and exact rotations 185/288, against 176 and 178 for the soft solver. Those two differences were +2.8 points (-1.4 to +7.3) and +2.4 points (-1.4 to +6.9). Log loss was higher for the filter in both.

## Effect of removing each component

| Filter with visual links | Polar, moving eye /288 | Bits | Apollo /52 | Bits |
|---|---:|---:|---:|---:|
| Complete | 172 | 1.771 | 35 | 2.844 |
| No bad skylines allowed | 164 | 4.450 | 23 | 15.053 |
| No bad links allowed | 170 | 1.859 | 33 | 2.428 |
| No shared drift | 172 | 1.846 | 36 | 2.799 |
| No tolerance for small map error | 172 | 1.875 | 35 | 2.844 |
| Every rotation reversed | 135 | 2.227 | 36 | 2.835 |

The allowance for bad skylines mattered most. In the training and calibration scenes at 86 N, one fixed-eye view in three scored so low at its true station and true orientation that the filter would call it bad. A rigid chain multiplies those views together, so one false skyline can veto the right station.

Reversing the rotations cost 37 decisions in the polar simulation and none on Apollo. The simulated links therefore carry station information, and the Apollo links as used here carry none that the filter can use. In a later check at the true station, the links raised the log evidence by a median of 4.3 nats in the moving-eye simulation and lowered it by 4.2 nats on Apollo.

## Overconfidence

This section and the next were done after the test. The filter was right as often as the soft solver but far more certain. In the moving-eye arm it gave 116 of 214 visible sweeps more than 99% confidence and seven of those were wrong. The refitted soft solver did so 34 times with no errors. The calibration blocks had chosen an output multiplier of 1.414. In hindsight half of that would have suited the polar test and about a third Apollo, so four calibration regions were not enough.

Motion can only help when several skylines are visible, and 114 of the 214 visible sweeps had one or two. With five or six views and exact rotations the filter identified 47/52 against 39/52 for the soft solver. ([Table](posthoc.csv))

## Apollo image rotations and complete turns

![Total turn of closed Apollo panoramas](loops.svg)

In 14 of the 52 panoramas the archived image links form a complete ring, and chaining them around the ring should return the camera to its start. All 14 overshoot, by 24 to 51 degrees about the vertical with a median of 38. The calculation uses no map, station or skyline, and all three missions show it. ([Loops](loops.csv))

Dividing each rotation angle by 1.112, 1.077 and 1.099 closes the median ring on Apollo 15, 16 and 17. The drift prior fitted to the training simulation has a mean excess of 1.2% and a spread of 2%, so the filter gave errors of this size little weight.

Foreground parallax is the likely main cause. A camera worn on the chest sits in front of the axis the astronaut turns about, and many matched features lie on ground a few meters away. An [earlier study](../adjustment/README.md) found that the same effect tilts the apparent rotation axis. In the same image pairs, features more than 16 degrees below the skyline gave rotations 3.3% larger than features within 4 degrees of it. A focal length 8 to 12% longer would also close the rings. We have not separated the two effects here.

**Correction, 26 December 2026.** An earlier version of this page said that the film's reference marks rule out a focal length error of that size. They do not. On the 831 frames without a raw-scan calibration the marks give a focal length 6% longer than the one used here. The [camera offset study](../camera_offset/README.md) measures it and separates the two effects.

We then made one exploratory replay with each panorama's rotations scaled so that its ring closes, using the mission median where there is no ring. The filter still identified 35/52, the refitted soft solver 37/52 and the archived one 38/52. Where neighboring skyline poses fit well at the true station, scaling removed most of the heading disagreement with the links. Several degrees of pitch and roll disagreement remained on Apollo 15 and 16, so a scale factor alone is not enough. ([Details](posthoc.txt))

## Proposed next experiment

Estimate the camera's offset from the turning axis together with the rotations, using ring closure as a check that needs no map. The simulator must first be able to produce an overshoot of this size from plausible body motion. Its foreground texture sits on an 8 cm grid, which is probably too coarse. Its ray geometry also rounded terrain heights to 12.5 cm through single precision arithmetic, which was found and corrected in the [camera offset study](../camera_offset/README.md). The Apollo rings have now been inspected, so a confirmatory test needs other film.

Files: [plan](plan.md), [methods](methods.md), [predictions](predictions.csv), [summary](summary.csv), [paired intervals](paired.csv), [development ablations](ablation.csv), [exploratory replay](loop_replay.csv).
