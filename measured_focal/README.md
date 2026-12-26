# Apollo results with the measured focal length

The [camera offset study](../camera_offset/README.md) found that most Apollo 15 to 17 photographs had been processed with a focal length about 6% too short. Here the main Apollo results are repeated with the measured value and nothing else changed. The trajectory filter, which joins the views of a sweep through uncertain image rotations, is then tested on Apollo panoramas that no map-based study here had scored. It is compared with the soft solver, which joins the views with a fixed penalty. The focal lengths, new panoramas, candidate stations, code and [plan](plan.md) were [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/8e1bf6e) before any station was scored with them.

- **Single photographs.** The terrain solver identified 594 of 1,184 photographs (50.2%) against 505 (42.7%) before.
- **Panoramas.** The skyline score rose from 42 to 46 of 52. The pose graph and the robust bundle stayed at 48, so their advantage over the skyline is now small and unsupported.
- **New film.** The trajectory filter identified 15 of 29 panoramas and the soft solver 17. The filter's gain on the known film did not carry over.

![Stations identified before and after the correction, and on new film](focal.svg)

## The known film again

Weights, thresholds and candidates are those of each study. The same programs with the old focal length first repeated all 32 [archived counts](control.txt). Intervals are 95% from resampled stations.

| Method | Before | After | Corrected / broken | Accuracy change, points | Log loss change, bits |
|---|---:|---:|---:|---:|---:|
| Single photographs, terrain solver | 505 | 594 of 1,184 | 116 / 27 | +7.5 (+4.4 to +11.2) | |
| **Masked panoramas** | | of 52 | | | |
| Skyline score | 42 | 46 | 4 / 0 | +7.7 (+0.0 to +16.7) | -0.383 (-0.717 to -0.109) |
| Skyline and image rotations | 44 | 45 | 1 / 0 | +1.9 (+0.0 to +6.0) | -0.363 (-0.691 to -0.088) |
| Independent pivot | 46 | 47 | 1 / 0 | +1.9 (+0.0 to +5.9) | -0.183 (-0.330 to -0.061) |
| Pose graph | 48 | 48 | 0 / 0 | 0 | -0.103 (-0.185 to -0.035) |
| Robust bundle | 48 | 48 | 0 / 0 | 0 | -0.084 (-0.161 to -0.023) |
| Skyline with DINOv2 | 44 | 46 | 2 / 0 | +3.8 (+0.0 to +9.3) | -0.228 (-0.415 to -0.073) |
| Skyline with NetVLAD | 42 | 47 | 5 / 0 | +9.6 (+3.9 to +15.1) | -0.445 (-0.826 to -0.131) |
| Skyline with the terrain head | 42 | 46 | 4 / 0 | +7.7 (+2.0 to +14.3) | -0.403 (-0.740 to -0.122) |
| Dense learned model | 43 | 46 | 3 / 0 | +5.8 (+0.0 to +11.8) | -0.368 (-0.671 to -0.115) |
| **Unmasked panoramas** | | of 52 | | | |
| Skyline score | 43 | 48 | 5 / 0 | +9.6 (+1.9 to +19.2) | -0.380 (-0.693 to -0.119) |
| Independent pivot | 46 | 49 | 3 / 0 | +5.8 (+0.0 to +11.9) | -0.148 (-0.282 to -0.038) |
| Robust bundle | 49 | 49 | 1 / 1 | 0 (-5.8 to +5.8) | -0.090 (-0.263 to +0.024) |
| **Six views, masked** | | of 52 | | | |
| Trajectory filter, links with offset | 37 | 45 | 9 / 1 | +15.4 (+5.9 to +26.3) | -0.823 (-1.345 to -0.383) |
| Soft solver, links with offset | 37 | 42 | 5 / 0 | +9.6 (+2.2 to +16.7) | -0.433 (-0.769 to -0.141) |

Mean log loss fell for every panorama method. Two totals fell. The twelve-view model with shared position and Sun went from 46 to 44, and one round of messages on the first pose graph from 50 to 49. That graph itself stayed at 49. ([All methods](rerun.csv), [decisions](decisions.csv))

On the Apollo 15 DESPINA gallery, Shared-Yaw with tilt correction rose from 35 to 40 of 261 photographs with v2 NetVLAD features, against 29 for NetVLAD alone (p = 0.50 over nine stations). With the v1 NetVLAD models it averaged 15.3% against 14.3% before, still below the 20.6% of NetVLAD alone.

## Advantage over the skyline score

With the old value several methods beat the skyline score. They were less affected by the wrong scale, and most of their advantage disappears with the right one. This comparison was added after the freeze.

| Advantage over the skyline score | Before, points | After, points | After, bits |
|---|---:|---:|---:|
| Masked: independent pivot | +7.7 (+1.9 to +14.3) | +1.9 (-4.1 to +8.3) | -0.086 (-0.271 to +0.058) |
| Masked: pose graph | +11.5 (+3.6 to +21.6) | +3.8 (-3.4 to +11.8) | -0.160 (-0.394 to +0.029) |
| Masked: robust bundle | +11.5 (+3.5 to +21.6) | +3.8 (-3.4 to +11.8) | -0.156 (-0.395 to +0.038) |
| Unmasked: robust bundle | +11.5 (+0.0 to +23.2) | +1.9 (-4.3 to +8.0) | -0.247 (-0.663 to +0.048) |
| Six views: trajectory filter | 0.0 (-13.0 to +12.3) | +7.7 (-1.9 to +18.0) | -1.557 (-2.872 to -0.418) |

After the correction no method that uses whole panoramas has a supported advantage over the skyline score. These methods now miss four to seven masked panoramas each, so this film can no longer separate them well. The filter with six views is the exception, through its log loss.

The same holds for film calibration. Photographs rectified from raw scans had seemed to help (505 against 461 for the ordinary crops, 55 corrected and 11 broken). With the right scale for both, the totals are 594 and 590. Most of that earlier gain came from the scale. ([Output](contrasts.txt))

## New film

The [29 panoramas](panoramas.json) come from Apollo 11, 12, 14, 15 and 17. Apollo 15 and 17 are compared with the 11 and 13 stations of the mission. The other missions stayed within a few kilometers, so each panorama is compared with its own station and ten decoys drawn before the test. All methods use six views and the settings frozen in the camera offset study.

| Method | Apollo 11 /5 | 12 /7 | 14 /9 | 15 /5 | 17 /3 | All /29 | Bits | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Filter, links with offset | 0 | 1 | 9 | 3 | 2 | 15 | 2.177 | .513 |
| Filter, rotation-only links | 0 | 0 | 7 | 3 | 3 | 13 | 2.695 | .705 |
| Filter, no links | 0 | 0 | 9 | 3 | 3 | 15 | 2.194 | .528 |
| Soft solver, links with offset | 1 | 2 | 9 | 3 | 2 | 17 | 2.108 | .549 |
| Soft skyline score, no links | 1 | 2 | 9 | 3 | 2 | 17 | 2.173 | .564 |
| Soft solver, archived settings | 0 | 0 | 9 | 3 | 2 | 14 | 1.970 | .556 |

| Primary comparison for the filter | Accuracy, points | Log loss, bits | Corrected / broken | Supported |
|---|---:|---:|---:|---|
| Soft solver, links with offset | -6.9 (-9.1 to -4.0) | +0.069 (-0.358 to +0.448) | 0 / 2 | no |
| Filter, rotation-only links | +6.9 (-3.3 to +20.8) | -0.517 (-0.789 to -0.328) | 3 / 1 | yes, by log loss |

The first interval excludes zero but rests on two panoramas (exact sign test p = 0.50). It is too narrow, because the Apollo 11 panoramas share one station and those of Apollo 12 two. The filter is not shown to be worse. It has shown no advantage on new film.

**Relief.** The filter and the soft solver identified all nine Apollo 14 panoramas, against the decoys and also against the eleven stations of that mission. In the second case the filter with rotation-only links got 5 of 9. The mare sites of Apollo 11 and 12 have horizons with a standard deviation of only 0.6 and 0.4 degrees. The filter got 1 of 12 there and the soft solver 3 of 12, where guessing gives about one. On Apollo 11 the filter gave the true station less probability than a uniform guess would (log loss 6.0 against 3.5 bits).

**Image links.** Links with the offset are consistent with the terrain, since reversing them cut the filter from 15 to 8 correct. They did not add correct decisions to the filter without links, which also got 15. A control that may not discard a bad view got 18, the highest total here. It had done worse than the full filter on the known film (42 against 45) and in the polar simulation (160 against 175), so we do not adopt it on this evidence.

Both Apollo 15 panoramas taken from the lunar module's top hatch, about 7 m up, were missed by every method in the table. All predictions above 90% confidence were right for the filter (9 of 9), and 12 of 13 for the soft solver. ([Predictions](unscored.csv), [paired intervals](unscored_paired.csv))

## Checks

- [audit.py](audit.py) recomputed the decisions, log losses and Brier scores from the station scores with separate code. None differed. ([Output](audit.txt))
- With the film magazine medians of the last study in place of the scan scale, single photographs give 593, the filter 45 and the soft solver 40.
- The scan scale closes complete turns on known film as well as the magazine medians do, with a median excess of 1.5 against 3.4 degrees and a median size of 3.4 against 3.5.
- The terrain models of Apollo 11 and 12 agree with SLDEM2015 in height without any shift, so misplaced maps do not explain the misses there. ([Output](registration.txt))

## Limits

- The known film has been used in many studies here, and a 47 degree field of view was already known to help Apollo 15.
- The new film has 29 panoramas at 18 stations. Only a large difference between methods could have been detected.
- The decoys test recognition within a region. They are not places where astronauts stood.
- Image descriptors were not recomputed, and photographs that were cropped wrongly keep their old image center.
- Earlier studies in this repository keep their archived numbers.

## Next step

Skylines identify hilly sites, and flat sites are where the methods fail. The next test should ask whether craters and slopes within a few hundred meters, taken from the 2 m terrain models, can identify flat sites. It should be developed on simulated mare terrain, because the Apollo 11 and 12 panoramas have now been scored.

Files: [plan](plan.md), [methods](methods.md), [focal lengths](focal.csv), [report output](report.txt), [code](rescore.py).
