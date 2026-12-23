# Terrain-conditioned contrastive retrieval with Shared-Yaw

**The terrain-supervised head with Shared-Yaw identified 42 of 52 masked Apollo panoramas.** Skyline alone and NetVLAD with the same verifier also identified 42. DINOv2 CLS with verification identified 44. Removing the shared-heading constraint from the terrain head left all 52 station choices unchanged.

[Protocol](plan.md) | [Frozen heads and calibration](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/415a5b8) | [Methods and reproduction](methods.md) | [All scores](summary.csv) | [Paired comparisons](paired.csv)

## Frozen comparison

This is closed-set recognition within a known mission. A query panorama supplies multiple photographs of one station. The gallery has 24 headings and two lighting conditions per candidate station. Each image has its own estimated yaw. Each verified method combines its visual scores with the same masked skyline proposals. The primary count gives each panorama one vote.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Frames /1,184 | Simulated sweeps /48 |
|---|---:|---:|---:|---:|---:|---:|
| DINOv2 CLS | 2 | 1 | 2 | 5 | 111 | 7 |
| DINOv2 mean patch | 1 | 2 | 2 | 5 | 108 | 9 |
| NetVLAD | 1 | 0 | 1 | 2 | 101 | 12 |
| Ordered head | 1 | 1 | 2 | 4 | 107 | 11 |
| Terrain head | 2 | 1 | 3 | 6 | 121 | 12 |
| Skyline only | 10 | 12 | 20 | 42 | 492 | 41 |
| DINOv2 CLS + Shared-Yaw | 10 | 13 | 21 | **44** | **511** | 42 |
| DINOv2 mean patch + Shared-Yaw | 10 | 13 | 21 | **44** | 507 | 42 |
| NetVLAD + Shared-Yaw | 10 | 11 | 21 | 42 | 500 | **45** |
| Ordered head + Shared-Yaw | 10 | 13 | 21 | **44** | 502 | 42 |
| Terrain head + Shared-Yaw | 10 | 12 | 20 | 42 | 501 | 42 |

The appearance-only results are close to the uniform chance expectation of 5.0 correct panoramas across these mission lists. Simulated independent sweeps are difficult too. In this experiment, giving a method skyline evidence changes the task substantially. The verified comparisons and the skyline-only control are essential for interpreting the improvement.

| Verified method | Log loss in bits | Brier sum |
|---|---:|---:|
| Skyline only | 1.362 | 0.273 |
| DINOv2 CLS | **0.908** | 0.252 |
| DINOv2 mean patch | 1.306 | **0.245** |
| NetVLAD | 1.556 | 0.281 |
| Ordered head | 1.349 | 0.258 |
| Terrain head | 1.339 | 0.261 |

Against verified NetVLAD the terrain head won two and lost two. Its paired accuracy difference had a 95% percentile interval from -7.5 to +7.5 percentage points. Against skyline alone it won one and lost one. Against verified CLS it won none and lost two. Intervals use 20,000 station-cluster resamples stratified by mission. With only 31 stations across three previously studied missions, small differences are uncertain. No superiority claim is supported for the terrain head.

## Does shared heading explain the result?

With the same terrain-head weights, independently integrating the two headings produced 42 hits, the same choices as the primary model. Adding 180 degrees to the visual heading relative to the skyline produced 43 hits and changed four decisions. Log losses were 1.339 bits for aligned, 1.361 for independent and 1.366 for rotated. The correct yaw relation made little difference to this implementation. This test uses a discrete gallery and three skyline peaks. It does not reproduce every component of the earlier level-camera [LunarSim study](../HorizonStudy/README.md).

## Positive control added after evaluation

Can the learned descriptor match the same terrain when only the light changes? We queried each standard render against every station and heading under the opposite solar azimuth, in both directions, without any skyline verifier. The values below are proportions of correct stations. All inputs in this table are synthetic, including those generated at Apollo coordinates.

| Descriptor | Four held-out regions, 2,304 views | Apollo maps, 1,488 views |
|---|---:|---:|
| DINOv2 CLS | 59.7% | 67.9% |
| NetVLAD | 87.9% | 83.2% |
| Ordered head | 91.5% | 88.6% |
| Terrain head | 91.9% | 90.3% |

The terrain head also recovered the exact station and heading in 86.1% of the Apollo-map trials. This easy control shares a renderer, camera pose and geometry across lighting conditions. The small difference from the ordered control limits what can be attributed specifically to depth supervision. [Control results](lighting.csv)

## Scope and files

All heads use frozen DINOv2 ViT-S/14 features. The backbone has external pretraining. All task-specific training and calibration used simulation alone. The NetVLAD baseline is a new pooling head trained on the same pairs, not a published end-to-end checkpoint. The archived Apollo scans were processed with the earlier film calibration and fiducial masks. Geometry, shadows, film response and attitude differ between the gallery and the real photographs. The experiment does not isolate one source of that discrepancy.

[Training losses](train.json) | [Calibration](config.json) | [Panorama decisions](panoramas.csv) | [Frame decisions](frames.csv) | [Archive hashes](archive.sha256)

Run `python replay.py` and `python audit.py` here to recompute results from the released cosine matrices and masked pose archives. See [methods](methods.md) for full training and rendering instructions.
