# Surface orientation with independently checked solar geometry

The primary method improved recognition on simulated polar panoramas from 99 to 109 of 144. At 1 degree solar elevation it tied the skyline baseline. On masked Apollo photographs it identified 39 of 52 panoramas, two fewer than the skyline baseline. **Keep the masked robust bundle as the Apollo reference.**

[Freeze 5fb1c2c](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/5fb1c2c) | [Protocol](plan.md) | [Geometry, time sources and replay](methods.md) | [Scores](summary.csv) | [Paired intervals](paired.csv) | [Predictions](predictions.csv)

## What was tested

At a terrain fold, changing the Sun can flip image contrast while preserving the axis along which the surface normal changes. We tested that axis and a signed gradient predicted from the Sun direction. The joint method combines both terms. The axis has a geometric invariance in the rank-one limit. Full illumination invariance is not established.

Training used 24 simulated stations, calibration used 12 others, and the nonpolar test used a further 36. No polar or Apollo scores entered fitting. For Apollo, Skyfield DE421 and JPL Horizons DE441 agreed within 0.00006 degrees on each coordinate across 49 distinct input times for 52 panoramas. Mission landing and ascent angles agreed with NASA's published table within 0.05 degrees. Panorama times are approximate, with five recovered from the Lunar Surface Journal. Solar elevations ranged from 15.6 to 46.5 degrees. [Angles](solar.csv) and [independent checks](ephemeris_error.csv).

## Frozen station recognition

Each entry counts correct first choices. Axis, signed and joint rows include the skyline score. The last two lighting controls retain the joint weights. Apollo candidate sets contain 9, 11 and 11 stations respectively. Each simulation block has 12 candidates.

| Method | Nonpolar /36 | North /72 | South /72 | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Apollo /52 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skyline | 34 | 47 | 52 | 10 | 11 | 20 | 41 |
| Axis | 34 | 46 | 52 | 10 | 11 | 21 | 42 |
| Signed | 35 | 55 | 58 | 10 | 9 | 19 | 38 |
| Joint (primary) | 35 | 50 | 59 | 10 | 10 | 19 | 39 |
| Sun turned 90 degrees | 26 | 27 | 30 | 8 | 6 | 18 | 32 |
| Sun reversed | 6 | 16 | 16 | 9 | 5 | 17 | 31 |
| Robust bundle | n/a | n/a | n/a | 11 | 16 | 21 | 48 |
| Bundle + joint increment | n/a | n/a | n/a | 11 | 11 | 20 | 42 |

All 1,184 Apollo photographs used the estimated fiducial masks. 1,108 passed the archived visibility threshold. Compared with skyline, the joint model corrected five panoramas and lost seven (95% station bootstrap interval for accuracy change -17.9 to +9.8 percentage points). Mean top confidence rose from 89.1% to 94.2% despite accuracy falling to 75%. Log loss increased from 1.362 to 3.159 bits and Brier from 0.255 to 0.451. The same joint increment cost the bundle six correct decisions. These missions have been used in earlier research.

At the true Apollo station the signed score preferred the ephemeris direction over the opposite direction on 45/52 panoramas. Perturbing both Sun angles by plus or minus one degree produced 40 and 39 correct joint choices. This suggests that gross illumination direction is detectable, while fine ephemeris accuracy alone does little to distinguish stations. [Exploratory diagnostic](diagnostic.csv).

## Polar lighting

These are synthetic ground images over measured LOLA terrain near 86 N and 86 S. Each hemisphere has two new blocks, each with 12 stations. Each station contributes the same 12-frame trajectory at three solar elevations. The 144 trials therefore represent 48 distinct stations. The terrain model resolves broad features and misses small occluders. These results do not validate an Artemis landing site.

| Sun elevation | Usable frames /576 | Skyline /48 | Axis /48 | Signed /48 | Joint /48 | South skyline /24 | South joint /24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 degree | 365 | 29 | 28 | 31 | 29 | 13 | 16 |
| 3 degrees | 434 | 33 | 32 | 39 | 37 | 18 | 20 |
| 5 degrees | 487 | 37 | 38 | 43 | 43 | 21 | 23 |

The primary model gained 19 decisions and lost nine. The paired interval was +0.7 to +13.9 percentage points conditional on these four blocks. Polar Brier improved from 0.416 to 0.386, while log loss worsened from 1.650 to 2.041 bits. The probability assigned to some true stations was extremely low. Signed alone with skyline had the highest polar accuracy (113/144) and Brier performance (0.331). Its log loss was 2.108 bits.

Two follow-ups qualify the gain. [Across all three illuminations](consistency.csv), signed recognized the same station correctly throughout for 29/48 trajectories, skyline for 25 and joint for 24. Using just the [353 frame positions](matched_frames.csv) that passed the visibility threshold under every illumination, joint scored 100/144 versus 97/144 for skyline and 104/144 for signed. This diagnostic requires all three conditions and changes the available evidence. It does not isolate a causal visibility effect.

## Displaced-template check

The original circular shift can bring padding gradients into the valid interior. A [flat-plane test](checks.py) exposed this in the shifted axis term. The primary, unshifted and wrong-Sun terms passed. Treat the original shift scores as compromised. A [post-freeze comparison](common_support.csv) excluded borders, wrapped columns and invalid source footprints from both arms without changing weights. Aligned versus displaced scored 105 versus 91 on polar imagery and 39 versus 36 on Apollo. The matched support changes the aligned score too.

The next useful experiment is to separate failure to observe a surface from evidence against a location. Calibrate an abstention rule on independent low-light simulations with shadowed terrain and evaluate the coverage needed to keep false confident fixes rare. A real low-Sun ground dataset with independent pose and clock records would be necessary to test transfer.
