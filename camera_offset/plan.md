# Camera offset: test protocol

Written before any test scene was rendered, before any Apollo 11, 12 or 14 panorama was opened in this repository's motion studies, and before the new links or the new focal lengths touched Apollo 15, 16 or 17.

## Question

The [last study](../uncertain_motion/README.md) found that image rotations around complete Apollo 15 to 17 panoramas exceed a full turn by 24 to 51 degrees. Two causes were open: a camera carried in front of the axis the astronaut turns about, and a wrong focal length. Here the rotations are estimated together with the camera's offset, and the focal length is measured from the film. Do the turns then close on film that has not been used for this, and does the trajectory filter gain from it?

## What was measured on known film before this plan

The reseau crosses on the processed frames of Apollo 15 to 17 are 97 to 98 pixels apart. With the 10 mm spacing of the plate and the 61.1 mm focal length on the lens data sheet this gives about 596 pixels. All earlier studies used 561.7 pixels for these frames, and 568.9 for the frames rectified from raw scans, where 579.3 follows from the same data sheet. No ring, pose or station result was computed with the new values before the freeze. The rule for the focal length is fixed in [film.py](film.py): the median cross spacing of each film magazine times 6.11, and 579.3 for rectified frames.

## Data roles

| Role | Data | Use |
|---|---|---|
| Training | simulated blocks 301 to 308 | link errors, filter and control settings |
| Calibration | simulated blocks 321 to 328 | output multiplier and safety share |
| New film | the 20 cataloged panoramas of Apollo 11, 12 and 14 | one test of ring closure |
| Polar test | simulated blocks 401 to 412 at 80 S | one evaluation of recognition |
| Known film | masked Apollo 15, 16, 17 | one replay of ring closure and recognition |

The polar test has twelve regions at longitudes 8, 38, ..., 338 E. Their terrain spans 78.75 to 81.25 S and was not used before. Each region has eight stations that are also the candidate set, with the Sun at 0.15, 0.45 and 0.85 degrees. Each scene is rendered from a fixed eye and from a camera carried off the turning axis.

## Methods

Every method sees the same images, scoring views and candidate horizons. Links come in two kinds: one rotation per image pair as before, and rotations estimated with the offset. Each kind has its own error model. The trajectory filter, the previous soft solver and the rigid trajectory are each fitted for each kind on the same simulation. The skyline score and the filter without links use no motion. The soft solver with its archived settings is kept for reference. All methods share the same calibration of the output multiplier and of a safety share, the assumed fraction of sweeps that carry no information.

## Outcomes and decision rules

1. **New film.** For every complete turn, the absolute excess over 360 degrees with each kind of link at the same calibrated focal length. The closing link is never used to estimate the offset. The offset model is supported if its excess is smaller in a two-sided Wilcoxon signed rank test at 0.05. With fewer than six complete turns the test is inconclusive by design.
2. **Polar recognition, moving camera.** The filter with offset-aware links against the filter with rotation-only links, and against the soft solver with offset-aware links.
3. **Apollo 15 to 17 recognition.** The same two comparisons on the 52 panoramas at the calibrated focal length. This film has been used many times and its rings prompted the study, so it is a replay and not a confirmation.

For recognition we report unique top-1 accuracy with ties as failures, log loss in bits and Brier score, with 95% intervals from 20,000 paired resamples of stations within each block or mission. Sweeps without a usable skyline stay in the denominator. A comparison is supported if the interval for accuracy or log loss excludes zero in favor of the first method and the other point estimate is no worse. All other comparisons are secondary. Nothing changes after the freeze, and later analyses will be labeled post hoc.
