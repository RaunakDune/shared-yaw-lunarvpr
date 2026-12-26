# Does better tracking help identify a lunar station?

On 96 new south polar sweeps, adding 4 Hz camera corrections to a simulated 100 Hz gyro reduced median end-of-sweep rotation error by 42%. Station recognition fell from 66/96 with skylines alone to 57/96 with fusion. **Replacing the estimated relative rotations with exact rotations left all 96 station decisions unchanged.**

The [protocol](plan.md), renderer and fitted parameters were [frozen before testing](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/f68604a). Training used 32 simulated sweeps and calibration used 16 in a separate region. The fitted correction takes 75% of the visual residual within a 1 degree gate. All methods scored the same six views. We tested rotation around a fixed camera center. The persistent terrain is a world-coordinate height field used to generate images. The estimator has access to orbital horizons and image correspondences. It does not reconstruct a 3D map or estimate translation.

## South polar simulation

Four new regions at 86 S each supplied eight candidate stations. Each station was photographed in simulation at three solar elevations, with regional LOLA relief and synthetic local rocks, depressions and albedo. The paired control shifted albedo between photographs. Each arm contains 2,304 rendered frames. The scorer counts tied first places as failures.

| Method | Complete chains / 96 | Median endpoint error | P90 | Correct / 96 | Log loss (bits) | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Skyline alone | - | - | - | 66 | 1.610 | .490 |
| Visual 1 Hz | 0 | - | - | 66 | 1.610 | .490 |
| Visual 2 Hz | 18 | 0.188 deg | 0.809 | 61 | 1.517 | .455 |
| Visual 4 Hz | 20 | 0.134 deg | 1.227 | 60 | 1.501 | .447 |
| Gyro | 96 | 1.332 deg | 2.663 | 57 | 1.506 | .443 |
| Fusion 2 Hz | 96 | 0.865 deg | 1.810 | 57 | 1.503 | .443 |
| Fusion 4 Hz | 96 | 0.779 deg | 1.748 | 57 | 1.504 | .443 |
| Exact relative rotation | 96 | 0 | 0 | 57 | 1.504 | .443 |

Visual endpoint errors cover only completed sweeps. All station scores include every sweep. At 0.15, 0.45 and 0.85 degrees, skyline alone scored 19, 23 and 24 out of 32. Dense fusion scored 15, 20 and 22.

With fixed texture, dense visual tracking connected 277/480 intervals and 20 complete sweeps, versus 70/480 and 10 with shifting texture. Holding skyline observations fixed and switching to the shifted matches gave 63 visual and 57 fused correct stations. Persistent texture reduced mean fused endpoint error by 0.390 degrees (95% paired interval 0.212 to 0.579).

Dense fusion reduced mean endpoint error by 0.621 degrees versus gyro (0.403 to 0.842) and by 0.145 degrees versus 2 Hz fusion (0.033 to 0.256). Against skyline alone, its accuracy change was -9.4 percentage points (-17.7 to -3.1). Log loss improved by 0.107 bits, with the interval for the improvement spanning zero (-0.098 to 0.296). These [paired intervals](paired.csv) resample stations within regions, keeping repeated lighting conditions together. Four regions give limited geographic coverage.

### Why did the ranking change?

A [post hoc check](support.csv) found 15 sweeps without usable skylines and 27 with only one. Motion could affect only the remaining 54. With exact rotations, nine correct decisions became wrong, two wrong decisions changed to another wrong station and no mistakes were corrected. In seven of those nine losses at least one view lacked a retained true-station pose within 10 degrees of the actual camera orientation. The same problem occurred in eight of the 43 retained successes among the 54. This association suggests checking the three-proposal approximation before improving the gyro further. A useful next control would integrate over a shared initial orientation directly on the full skyline likelihood surface, propagating it to each view using measured rotations.

## Fiducial-masked Apollo photographs

No synchronized astronaut gyro series was available. We tested image tracking at different frame spacings on the existing 52 panoramas. These are repeated benchmark evaluations. There is no physical frequency assigned to the film sequence.

| Mission | Skyline | Every intermediate frame |
|---|---:|---:|
| Apollo 15 | 9/14 | 9/14 |
| Apollo 16 | 9/16 | 8/16 |
| Apollo 17 | 19/22 | 19/22 |
| Total | 37/52 | 36/52 |

Dense tracking connected 202/260 intervals and nine full sweeps. Alternate frames connected 158 and three. Recomputing all direct keyframe pairs from masked photographs in a supplementary check raised the cached interval count from five to 35, with zero complete sweeps and 37 correct decisions. Dense tracking changed accuracy by -1.9 points versus skyline (-5.9 to 0.0). Log loss rose from 2.121 to 2.129 bits and Brier from .439 to .447.

See [methods](methods.md), [summary](summary.csv), [individual predictions](predictions.csv) and [matched controls](same_views.csv). Run python study.py, python audit.py and python diagnostic.py here to reproduce the scores and the exploratory check.
