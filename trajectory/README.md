# Does integrating over the initial camera orientation recover lost fixes?

The previous solver kept three poses per frame and allowed them to disagree with the image tracks. Here all connected views must follow one trajectory. We integrate over its starting orientation using all headings and local pitch and roll quadrature. The model uses a robust skyline score and a uniform station prior. It treats the relative rotations as exact within each connected run, including when they come from noisy sensors.

## Perfect rotations first

On the [previous 96 simulations](../persistent/README.md), the pilot recovered six of the nine correct skyline decisions that the earlier motion solver had lost. It also made new mistakes. It scored 60/96 versus 57/96 with the earlier motion solver and 66/96 with the original skyline model. A finer grid changed zero shared and one independent decision in the first 24 trials. This checks numerical resolution in one region only.

We trained score weights on 32 simulated sweeps and calibrated the posterior scale on 16 more in a separate region. The [frozen protocol and code](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/f8fbbb3) preceded both test runs. The pilot is excluded from the frozen test.

## Fresh south polar terrain

We rendered 32 new stations in four regions at 86 S. Each region supplied eight candidate stations. The three solar elevations per station give 96 sweeps, with 24 images each in the persistent texture arm. The six geographic scoring views stay fixed. Twenty-five sweeps had no usable skyline and count as failures.

| Method | Correct / 96 | Log loss in bits | Brier |
|---|---:|---:|---:|
| Original skyline | 57 | 1.435 | .426 |
| Independent orientation integrals | 54 | 1.484 | .439 |
| Previous solver, exact rotations | 63 | 1.140 | .334 |
| Shared trajectory, exact rotations | 59 | 1.572 | .470 |
| Previous solver, simulated gyro and vision | 63 | 1.140 | .334 |
| Shared trajectory, simulated gyro and vision | 58 | 1.615 | .476 |
| Previous solver, vision | 63 | 1.152 | .339 |
| Shared trajectory, vision | 59 | 1.586 | .476 |

At 0.15, 0.45 and 0.85 degrees the fused shared solver scored 19, 18 and 21 out of 32. Compared with the previous fused solver, accuracy changed by -5.2 percentage points (95% paired interval -13.5 to +2.1). Log loss rose by 0.475 bits (0.133 to 0.895). With perfect rotations the accuracy change was -4.2 points (-12.5 to +4.2). The pilot gain did not repeat.

## Fiducial-masked Apollo

The previously studied film panoramas have visual tracks only. There is no synchronized gyro record in this archive. Each mission has its own candidate set.

| Method | Apollo 15 | Apollo 16 | Apollo 17 | Total | Bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Original skyline | 9/14 | 9/16 | 19/22 | 37/52 | 2.121 | .439 |
| Previous solver, vision | 9/14 | 8/16 | 19/22 | 36/52 | 2.129 | .447 |
| Independent integrals | 9/14 | 8/16 | 18/22 | 35/52 | 2.617 | .483 |
| Shared trajectory, vision | 1/14 | 1/16 | 7/22 | 9/52 | 3.565 | .913 |

Compared with the previous visual solver, the change was -51.9 percentage points (-66.7 to -37.5). All intervals use 20,000 paired station resamples within regions or missions. They describe variation within these sets. Repeated use of Apollo and the small number of polar regions limit generalization.

## Why the rigid trajectory failed

In a post hoc check we supplied the true station and took the highest scoring individual pose in each usable view. We transferred that pose to the next connected usable view using the measured rotation. For each pair we computed the edge-confidence-weighted median absolute elevation residual in the destination image. The table gives the median over pairs in degrees.

| Data | Pairs | Destination fitted separately | Transferred | Rotation reversed |
|---|---:|---:|---:|---:|
| Polar, exact | 182 | .040 | .569 | 7.338 |
| Polar, fused | 182 | .040 | .527 | 7.299 |
| Apollo, visual | 184 | .068 | 5.401 | 9.371 |

These are skyline residuals, not ground-truth attitude errors. An independently fitted pose can absorb map and image errors or choose the wrong heading. The comparison cannot separate those effects from tracking drift, camera translation or calibration errors. At a common score weight of one, independent integration still scored 34/52 versus 9/52 on Apollo.

The current evidence favors retaining the previous soft rotation constraints. A follow-up could propagate a distribution over rotation increments with an explicit chance of a bad link, testing the drift model on simulated trajectories before touching Apollo.

[Methods and reproduction](methods.md) ? [Pilot](pilot.csv) ? [Predictions](test.csv) ? [Summary](summary.csv) ? [Paired intervals](paired.csv) ? [Transfer diagnostic](transfer.csv)
