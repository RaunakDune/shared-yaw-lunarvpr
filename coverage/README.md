# Visibility-aware landmark acquisition from five viewpoints

More viewpoints improved coverage in simulation. They did not improve recognition over the skyline on Apollo. With learned match weights, dense acquisition identified 42 of 52 masked panoramas and increased mean log loss by 0.223 bits. Keep the skyline baseline for this comparison.

[Protocol](plan.md) | [Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/8f3b873) | [Methods and replay](methods.md) | [Decisions](predictions.csv) | [Scores](summary.csv) | [Station bootstrap](paired.csv)

## Apollo station recognition

We used the same 1,184 fiducial-masked images grouped into 52 panoramas at 31 stations. Each panorama is classified within its mission. We trained the descriptor and usability predictor on simulation alone using a frozen pretrained backbone. We calibrated on two other simulation regions and froze all scoring choices before evaluation. These Apollo missions have appeared in earlier studies. Each variant retains the skyline attitudes and uses the same station score coefficient.

| Reference sampling | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Skyline only | 10 | 12 | 21 | 43 | 1.361 | .273 |
| Center, 64 rays | 11 | 7 | 21 | 39 | 1.717 | .388 |
| Center, 256 rays | 11 | 7 | 21 | 39 | 1.831 | .411 |
| Five positions, 256 rays total | 11 | 10 | 21 | 42 | 1.596 | .329 |
| Five positions, 64 rays each | 11 | 11 | 21 | 43 | 1.530 | .319 |
| Five dense, uniform weights | 11 | 11 | 21 | 43 | 1.412 | .273 |
| Five dense, shifted associations | 11 | 11 | 21 | 43 | 1.423 | .270 |
| Five dense, learned weights | 11 | 10 | 21 | 42 | 1.584 | .338 |

The full model corrected one panorama on Apollo 15 and lost two on Apollo 16. Resampling stations within missions 20,000 times gave paired 95% percentile intervals of -11.3 to +4.8 percentage points for accuracy and +0.021 to +0.460 bits for loss relative to skyline. Mean confidence rose from 88.8% to 90.6% as accuracy fell. Uniform weights and deliberately shifted correspondences both matched skyline accuracy. The experiment provides no positive evidence for the learned weights on Apollo. The sample contains few discordant stations.

## Where the extra viewpoints helped

There are 48 held-out synthetic sweeps at 24 sites in six NAC regions. Each region is a four-way recognition problem using a noisy camera attitude shared across candidate sites. Skyline evidence is constant by design, so uniform chance is 25%. The simulation and Apollo classification tasks differ. Visibility uses known pose for diagnosis only. Counts include repeated terrain observations from different viewpoints.

| Reference sampling | Visible rays | Sweeps without visible rays | Correct top-eight rays | Sweeps without a correct match | Sites identified /48 |
|---|---:|---:|---:|---:|---:|
| Center, 64 | 876 | 16 | 208 | 20 | 20 |
| Center, 256 | 3,561 | 12 | 825 | 14 | 23 |
| Five, 256 total | 2,736 | 11 | 733 | 11 | 21 |
| Five, 64 each | 3,432 | 10 | 920 | 12 | 26 |
| Five, 256 each | 13,804 | 9 | 3,600 | 10 | 26 |

At fixed ray count, distributing rays reduced the number of sweeps with no correct match but lost two site decisions. Quadrupling samples at five viewpoints added no correct site decisions in aggregate. Shifting associations reduced recognition to 10/48. These results support a geometric signal in simulation. [Coverage by displacement](coverage.csv)

The predicted probability of a visible top-eight match averaged 2.40% over eligible near rays, twice the observed 1.17%. Its Brier score of 0.01193 exceeded the 0.01161 constant test-rate reference. Useful matches were rare even before transfer to photography.

## Position at the known site

[Simulation calibration](config.json) selected weight 4 for station identity and 1 for position. With these respective weights, mean horizontal error was 19.60 m and 19.05 m against 19.00 m at the center. The position setting gave 8.34 m at 8 m displacement and 29.76 m at 30 m. Five discrete viewpoints constrain translation and the farthest queries lie beyond their convex hull. No surveyed Apollo camera offsets were used. [Per-sweep errors](errors.csv)

## Checks

The replay matches the previous Apollo skyline decisions and all six dense center visibility totals. The earlier sparse diagnostic selected reference headings with noisy yaw, yielding 893 visible rays. Repeating that convention with [verify.py](verify.py) reproduced all 48 counts in [noisy.txt](noisy.txt). Selecting headings with exact yaw gives 876. Both conventions leave 16 empty sweeps. The [archive checks](audit.py) account for the trailing line endings in the uploaded scripts. The checks and heading diagnostic were performed after scoring and did not change model weights or predictions.
