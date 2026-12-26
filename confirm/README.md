# Predicting visible terrain and checking a fix with a separate view

**The sixth-view check rejected nearly every proposed location.** The terrain planner confirmed 5 of 52 masked Apollo panoramas, 2 of 144 earlier polar sweeps and 13 of 144 new polar sweeps. All those accepted decisions were correct. On the new polar test they represented only eight distinct stations. Equally many correct fixes were available by ranking the same six-frame decisions by confidence alone.

[Protocol frozen at a3476b1](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/a3476b1) | [Methods and replay](methods.md) | [Decisions](decisions.csv) | [Summary](summary.csv) | [Paired intervals](paired.csv)

## Frozen comparison

The planner predicts which slopes receive direct sunlight, estimates how a panorama turns from acquired frames and requests views that may separate plausible stations. It reserves one sector for confirmation. After five observations it locks a provisional leader. The sixth image must rank that station first by itself, preserve the combined winner and pass an estimated 55 degree separation check. Every policy spends six observations. The old simulation-trained station decoder remains fixed.

We trained the observability predictor on 168 synthetic sweeps and calibrated the acceptance threshold on 120 others. Twenty-two calibration decisions passed, with one error. The test comprises 36 additional nonpolar simulated sweeps, 1,184 fiducial-masked photographs in 52 Apollo panoramas, and two sets of 144 simulated sweeps. The Apollo images and earlier polar blocks have appeared in previous research. The new south polar blocks were rendered after freezing. Each uses three paired lighting conditions per station at 86 S. These are simulations over measured LOLA terrain, without real polar surface photography.

| Sample | Six-frame correct / attempts | Correct / issued after confirmation | Coverage |
|---|---:|---:|---:|
| Nonpolar simulation | 34/36 | 9/9 | 25.0% |
| Apollo 15 | 10/14 | 3/3 | 21.4% |
| Apollo 16 | 10/16 | 2/2 | 12.5% |
| Apollo 17 | 19/22 | No fixes | 0% |
| Apollo combined | 39/52 | 5/5 | 9.6% |
| Earlier south polar | 31/144 | 2/2 | 1.4% |
| New south polar, 0.15 degrees | 26/48 | 3/3 | 6.3% |
| New south polar, 0.45 degrees | 28/48 | 4/4 | 8.3% |
| New south polar, 0.85 degrees | 24/48 | 6/6 | 12.5% |
| New south polar combined | 78/144 | 13/13 | 9.0% |

The scene sets differ markedly. The skyline detector found 794 usable images among 1,728 on the earlier polar set and 1,135 among 1,728 on the new one. Comparisons between methods use the same sweeps. Performance differences between the two sets cannot be attributed to a change in the algorithm.

## Did active sensing help?

| Six-frame station choices | Apollo /52 | Earlier south /144 | New south /144 |
|---|---:|---:|---:|
| Terrain and Sun, reserved sector | 39 | 31 | 78 |
| Terrain geometry only | 37 | 35 | 76 |
| Reversed Sun for planning only | 39 | 25 | 73 |
| Spacing within the same sectors | 37 | 21 | 75 |
| Terrain and Sun, unrestricted | 38 | 27 | 75 |
| Farthest spacing | 40 | 29 | 76 |
| Previous active policy | 40 | 38 | 76 |

Against the earlier active policy the new planner gained 1.4 percentage points on the new polar set (95% paired station bootstrap interval -5.6 to +8.3). On Apollo it lost 1.9 points (-10.3 to +5.9). The evidence does not establish a consistent localization advantage.

## What confirmation removed

Each cell below counts correct fixes over issued fixes for the terrain planner. The confidence threshold was 0.50. All arms require at least two usable views.

| Acceptance rule | Apollo | Earlier south | New south |
|---|---:|---:|---:|
| Final confidence | 32/38 | 14/18 | 51/57 |
| Also require the same leader after five and six views | 31/37 | 13/17 | 51/57 |
| Also require a standalone sixth-frame win | 11/13 | 4/5 | 18/19 |
| Also require estimated separation | 5/5 | 2/2 | 13/13 |

The strongest rejection came from requiring a single photograph to identify the station by itself. The separation test removed all six remaining Apollo 17 candidates, including four correct ones. Spacing within the reserved sectors gave 9/9 on Apollo under the same confirmation rule. In a [retrospective matched-count comparison](matched_count.csv), the five highest-confidence Apollo predictions and the thirteen highest-confidence new polar predictions were also correct. Their counts were chosen after evaluation. Neither comparison establishes a safe operational error rate.

## What the model learned about illumination

In a follow-up, we supplied only the first two images and scored the predicted usability of every remaining frame. The comparison fixes the set of views across planners. Lower Brier is better. The sweep mean assigns the same average terrain prediction to all unobserved indices in a panorama.

| Visibility forecast | Apollo | Earlier south | New south |
|---|---:|---:|---:|
| Terrain and Sun | 0.0627 | 0.2085 | 0.1461 |
| Terrain geometry only | 0.0959 | 0.3518 | 0.2362 |
| Reversed planning Sun | 0.0645 | 0.4066 | 0.3078 |
| Sweep mean | 0.0631 | 0.2087 | 0.1490 |
| Earlier history model | 0.1411 | 0.1862 | 0.1655 |

Most of the benefit comes from predicting whether a whole sweep is difficult. On the new blocks the highest predicted view was usable 71.6% of the time versus 66.3% for uniform selection. The interval for this lift spans zero (-0.9 to +10.9 points). See the [forecast comparison](forecast_summary.csv).

## Is the witness independent?

The [audit](audit.py) blanked the sixth frame in 752 replays across the terrain and prior active policies. The selected sequence, provisional leader and five-frame confidence were unchanged. This establishes that the sixth frame was withheld from the proposal. Shared terrain errors and related camera fits can still correlate the evidence.

In an exploratory [pose reconstruction](heading_check.csv), 86 new polar sweeps had two usable proposal views and a usable witness. The simulated yaw separation reached 55 degrees in 83 cases. The estimated gap reached that threshold in only 33, with 31 in common. Of 13 accepted cases, 12 showed no sampled field-of-view overlap. One at 255 E had a true yaw gap of 48.6 degrees and approximately 3.5% overlap. Equivalent independent pose truth was unavailable for Apollo.

The next test should use independently measured relative rotations to certify separation, then ask the withheld view to discriminate the two leading stations. The current rule requires a single image to beat the entire candidate set even after five images have narrowed the possibilities.
