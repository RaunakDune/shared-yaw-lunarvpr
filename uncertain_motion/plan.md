# Uncertain camera motion: test protocol

Written before any test scene was rendered and before the new model touched Apollo.

## Question

Can a trajectory posterior that carries uncertain relative rotations, shared drift, bad links and bad skylines improve station recognition over the previous solver, which lets poses disagree with the image motion through a capped penalty? The previous test showed that enforcing exact links reduced masked Apollo from 36/52 to 9/52.

## Data roles

| Role | Blocks | Use |
|---|---|---|
| Training | 101 to 108 | link error model, drift, score weight, view floor, map slack |
| Calibration | 121 to 124 | output multiplier and coverage of the link uncertainties |
| Polar test | 201 to 212 | one evaluation after the freeze |
| Apollo test | masked 15, 16, 17 | one evaluation after the freeze |

Test blocks sit at 83 S, at longitudes 7, 37, ..., 337 E. Their terrain spans 81.75 to 84.25 S. All earlier polar studies used 86 N or 86 S, so no terrain is shared. Each block has eight stations that also serve as the candidate set, and Sun elevations of 0.15, 0.45 and 0.85 degrees. Every scene is rendered twice from the same terrain, light, attitudes and noise: once from a fixed eye as before, and once from an eye that swings around the observer's body with a small focal length and principal point error. That gives 96 stations and 288 sweeps per arm.

Apollo has been used many times in this repository. It is a replay on known film, and results there do not count as an independent mission test.

## Methods

All methods see the same six scoring views, candidate horizons and image links. The new filter runs with visual links alone and, in simulation only, with the simulated gyro, gyro alone and exact rotations. Controls are the previous soft solver with its archived settings, the same solver refitted on the new training and calibration blocks, the skyline score without links, the rigid trajectory, and independent orientation integrals. Ablations at fixed settings remove the bad-view floor, the bad-link components, the shared drift state or the map slack, or transpose every link.

## Outcomes

Unique top-1 accuracy with ties counted as failures, log loss in bits, and Brier score. Sweeps with no usable skyline stay in the denominator with a uniform posterior.

The primary polar comparison is the filter with visual links against the refitted previous solver with visual links, in the moving-eye arm. The primary Apollo comparison is the same pair on the 52 film panoramas. Intervals are 95% percentile intervals from 20,000 paired resamples of stations within each block or mission, keeping all lights of a station together. A test supports the filter if the interval for accuracy or log loss excludes zero in its favor and the other point estimate is no worse. A better motion residual alone does not count.

Everything else is secondary and will be reported with corrected and newly broken decisions, by block, mission and Sun elevation. No setting changes after the freeze. Any later analysis will be labeled post hoc.
