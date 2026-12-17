# Apollo 16 replication and cross-mission comparisons

The Apollo 17 result did not carry over at the same level. On Apollo 16 the joint terrain solver identified the correct station for 49 of 143 calibrated frames. A local skyline feature matcher got 50 right. **Fitting camera attitude helped on both missions. The choice of skyline score mattered more on Apollo 17.**

We held the Apollo 17 camera model, pose priors, rejection threshold and regional terrain settings fixed. The [protocol](protocol.md) and [implementation notes](METHODS.md) describe the controls and their departures from published systems. The task is to pick one of 11 known stations per photograph. Uniform chance is 9.09%. Abstentions count as misses. No neighboring frames enter the decision.

## Matched photographs with film marks

| Method | Apollo 16, 143 photos | Apollo 17, 210 photos |
|---|---:|---:|
| Euclidean elevation distance | 10.49% | 8.10% |
| Normalized cross-correlation | 12.59% | 40.00% |
| Local skyline features with yaw voting | **34.97%** | 50.00% |
| Robust score, fixed pitch and roll | 13.99% | 20.48% |
| Euclidean distance after attitude fit | 31.47% | 66.19% |
| Correlation after attitude fit | 23.78% | 59.52% |
| Joint terrain and attitude solver | 34.27% | **75.24%** |

The single-frame feature method implements the detection and polynomial description in [Land et al.](https://ntrs.nasa.gov/citations/20250003770) with our own station scoring. The [horizon-mask literature](https://doi.org/10.1109/AERO58975.2024.10521112) motivates the profile controls. A full panorama and a single film frame supply different information. These are controlled adaptations, not scores from the authors' software.

The joint solver beat the feature matcher on 22 Apollo 16 frames and lost on 23. The two-sided station sign-flip p-value was 1.00. Against fixed attitude, the solver gained 29 net hits (20.28 points, p = 0.0234). After both scores used the same fitted poses, the solver gained four hits over Euclidean distance (p = 0.5625). On Apollo 17, it gained 19 hits over fitted Euclidean distance (p = 0.0078). The fits themselves use the joint solver's update rule. These comparisons isolate the final score given those alignments.

## Did the calibration result replicate?

Of 371 archived Apollo 16 frames, 348 were at sites with a corresponding reference position. The other 23 depict Station 10 Prime. Original film scans were available for 174 eligible photographs. The grid fit passed on 143, with 3,061 inlier marks. Median spacing was 506.37 raw pixels per 10 mm. Median leave-one-inlier-out error was 0.53 raw pixels, with 90% below 0.98 pixels. These measure scan fit after mark selection. Focal length remains fixed at 60 mm.

On these 143 frames, rectification increased recall from 42/143 (29.37%) to 49/143 (34.27%). It gained 12 hits and lost five, with six station wins, three ties and two losses (p = 0.1797). A common scale taken from Apollo 17 with the raw scan center also yielded 49 hits. The gain is smaller than on Apollo 17, and fitting an affine transform separately to each frame has no demonstrated advantage here.

## All eligible photographs

| Input and method | Apollo 16, 348 photos | Apollo 17, 575 photos |
|---|---:|---:|
| Original processed imagery, joint solver | 24.71% | 45.57% |
| Rectified where possible, joint solver | 26.72% | **52.00%** |
| Rectified where possible, skyline features | 28.45% | 36.35% |
| Exploratory equal-weight combination | **29.60%** | 47.13% |

For photographs without calibration, the mixed policy uses the processed scan. The joint solver abstained on 11 Apollo 16 and 45 Apollo 17 frames. The mixed Apollo 16 difference between joint and local features was six frames in favor of features (p = 0.8008). The exploratory combination adds station scores standardized separately within each query and method. It gained four hits over features on Apollo 16 but lost 28 relative to the joint solver on Apollo 17. This aggregation was tried after viewing the main results and does not supersede them.

## Terrain and interpretation

Across the eleven station maps, the median of the within-station median skyline relief was 0.30° on Apollo 16 and 0.84° on Apollo 17. After removing a linear slope, 37.27% of Apollo 16 map windows had less than 0.25° RMS relief, versus 4.32% for Apollo 17. Small variations can be difficult to distinguish from boundary errors and camera tilt. This map-only diagnostic is exploratory. It does not isolate the effects of geology, scan selection, viewing direction or station spacing.

The p-values use exhaustive paired sign flips over station groups, with no correction for multiple comparisons. The mission sample is small. Apollo 17 was previously examined, and site coordinates are proxies for camera positions. The findings support testing camera attitude and map coverage explicitly. They do not establish universal superiority over published skyline methods.

## Reproduce

From this directory run `python score.py`, `python relief.py` and `python fusion.py` with NumPy. See [methods and sources](METHODS.md), [all metrics](summary.csv), [paired tests](paired.csv), [station counts](stations.csv), [frame decisions](frames.csv), [terrain relief](relief.csv) and [fusion](fusion.csv).


