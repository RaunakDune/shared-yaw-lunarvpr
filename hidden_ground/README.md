# Relief missing from the map

A camera one meter above the ground sees small rises nearby as the horizon. A terrain model often does not contain them, so the skyline in the photograph stands above the skyline of the map. The matcher of the [last study](../south_pole/README.md) treated this like any other error and could not find the Chandrayaan-3 landing site. The matcher of this study knows that missing relief can only add ground in front of the skyline of the map. How rough the missing relief is stays unknown and is averaged over. The method and its [plan](plan.md) were made on simulation alone and [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/f9edaf7) before the test ground was rendered.

- **Low panoramas, simulated.** From six photographs with sparse links the new matcher identified 91 of 132 new places and the older one 83. With the links that image matches found the counts are 87 and 85, against 63 for the soft solver.
- **Drives, simulated.** From 6 to 20 single photographs along a path it identified 96 of 132 and the older one 97. The gain seen during development did not repeat.
- **Apollo.** On 89 panoramas that earlier studies had scored it identified 76 from six photographs, against 63 before. Without the missing relief the same program also identifies 63. Almost all of this gain comes from the sites of Apollo 11, 12 and 14, where the count rises from 14 to 26 of 29.
- **Chandrayaan-3.** The landing site now ranks 9th of 201 places. It was 94th before. Without the missing relief the new program ranks it 7th, so other changes brought this gain. The matcher gives the site a probability of 21% among eleven places, which does not locate the rover.
- **Surveyor 3 and 7.** On one new real panorama each, neither matcher found the landing site.

![A photograph from a low camera with the skyline of the map, the ground in that direction, correct first choices by method, and ranks of the real landing sites](hidden.svg)

All panoramas in the figure are scored from six photographs. In panel c each has 9 to 13 candidate places.

## Simulated tests

The [ground](methods.md) is mare, rolling mare and the Artemis regions of the last study, with cameras 0.7 to 1.2 m high. Maps of mare and rolling ground are blurred by 3 to 25 m. Each place is compared with ten others in its block. Values are correct first choices of 132 and log loss in bits.

| Method | Drives | Low panoramas, six views, sparse links | Six views, all links | All views, sparse links |
|---|---:|---:|---:|---:|
| Soft solver | | | 63 (2.48) | |
| Matcher of the last study | 97 (1.35) | 83 (1.68) | 85 (1.56) | 90 (1.53) |
| New without missing relief | 91 (1.37) | 82 (1.70) | | 89 (1.56) |
| New, bend up to 30 degrees | 97 (1.23) | 91 (1.48) | | 92 (1.42) |
| **New, bend up to 57 degrees** | **96 (1.26)** | **91 (1.46)** | **87 (1.44)** | **94 (1.43)** |
| New, true headings | 104 (0.98) | 92 (1.36) | | 98 (1.27) |

| New matcher against | Accuracy, points | Log loss, bits | Corrected / broken | Supported |
|---|---:|---:|---:|---|
| Last study, drives (primary) | -0.8 (-5.3 to +3.8) | -0.09 (-0.23 to +0.05) | 5 / 6 | no |
| Last study, low panoramas, sparse links (primary) | +6.1 (+0.8 to +12.1) | -0.22 (-0.38 to -0.06) | 12 / 4 | yes |
| Soft solver, low panoramas, all links (primary) | +18.2 (+10.6 to +25.8) | -1.04 (-1.28 to -0.79) | 29 / 5 | yes |
| Last study, standing panoramas (no loss) | +3.0 (-3.0 to +9.1) | -0.15 (-0.40 to +0.06) | 3 / 1 | yes |
| New without missing relief, low panoramas, sparse links | +6.8 (+2.3 to +11.4) | -0.23 (-0.35 to -0.12) | 10 / 1 | |
| New without missing relief, drives | +3.8 (-0.8 to +8.3) | -0.11 (-0.25 to +0.04) | 8 / 3 | |

Intervals are 95% from resampled stations. Resampled blocks give the same conclusions. ([Summary](test.csv), [paired intervals](test_paired.csv), [decisions](decisions.csv))

**Size of the gain.** It is small on simulation, and the sets disagree. The first nine development blocks gave 75 correct drives of 99 against 64. The calibration blocks gave 53 of 77 against 48, and the test showed no gain. Panoramas went the other way, with 49 against 50 of 77 on calibration ground and a gain only in the test. There an exact sign test of 12 against 4 gives p = 0.08.

**Standing height.** On 66 panoramas of the Artemis regions from 1.35 to 1.7 m the new matcher identified 64 from six views and the older one 62. With all views the counts are 65 and 63, but the log loss of the new matcher is higher, 0.26 against 0.12 bits. Averaging over an unknown roughness makes it less certain where the map is good.

**Hollows.** At 73 of the 132 stations ground within 60 m forms at least half of the horizon. There the new matcher identifies 35 panoramas from six views and the older one 31. With true headings the count is also 35. At the other 59 stations the counts are 56 and 52. A rise next to the camera hides the distant ground, and then little is left to compare with the map.

**Bent headings.** With the Sun headings of the drives bent on purpose by up to 50 degrees, the new matcher identifies 92 of 132 and the older one 86. The interval for this gain includes zero (-0.8 to +10.6 points), but the log loss falls by 0.21 bits (0.06 to 0.35). A limit of 57 degrees in place of 30 makes little difference, with 92 against 90 bent and 96 against 97 unbent.

## Photographs from the Moon

All of these photographs except the two Surveyor panoramas had been scored in earlier studies. The rows without missing relief were [added](real_plain.py) after the other results were known, to find out which part of the program made the difference.

**Apollo** (89 panoramas, camera taken as 1.55 m high). Correct first choices and log loss in bits.

| Method | All views | Six views | Six views, 29 from Apollo 11, 12 and 14 |
|---|---:|---:|---:|
| Last study, no Sun | 72 (1.38) | 61 (2.10) | 14 (3.25) |
| New, no Sun | 76 (0.68) | 65 (1.26) | 19 (1.67) |
| Last study, Sun heading | 75 (0.71) | 63 (1.69) | 14 (2.79) |
| New without missing relief, Sun heading | 77 (0.67) | 63 (1.32) | 14 (2.19) |
| **New, Sun heading** | **81 (0.42)** | **76 (0.78)** | **26 (0.72)** |

From six views the missing relief corrects 14 panoramas and breaks 1 (+14.6 points, +6.7 to +22.5). With all views it corrects 6 and breaks 2, and the interval includes zero (-1.1 to +11.2). Without and with it the counts are 0 and 4 of 5 at Apollo 11, 7 and 13 of 15 at Apollo 12, and 7 and 9 of 9 at Apollo 14. On the other 60 panoramas they are 49 and 50. The intervals treat panoramas as independent, though many come from the same few sites. No setting was chosen on this film, but earlier studies learned from it what to work on. The plan named no criterion for it. ([Counts](apollo.csv))

**Chang'e 3** (eight panoramas, cameras 1.5 and 2.6 m high). Panoramas whose site scored highest among eleven places.

| Method | All views | Six views | All views, sparse links | Six views, sparse links |
|---|---:|---:|---:|---:|
| Last study, no Sun | 5 | 4 | 4 | 3 |
| New, no Sun | 8 | 7 | 6 | 6 |
| Last study, Sun heading | 7 | 7 | 6 | 6 |
| New without missing relief, Sun heading | 7 | 7 | 6 | 7 |
| New, Sun heading | 8 | 7 | 7 | 8 |

With six views and no Sun the site ranks 17, 2, 1, 2, 2, 1, 1 and 1 among 201 places. Before, it ranked 120, 9, 11, 80, 3, 1, 1 and 1. All eight panoramas show one site, so these counts give no accuracy. With the Sun heading the log loss does not improve. It is 0.75 bits with all views, against 0.50 before, and 0.89 in both cases with six. ([All conditions](real.csv))

**Chandrayaan-3** (19 single photographs, camera 0.9 m high). These photographs led to this study.

| Method | Rank of 11 | Rank of 201 |
|---|---:|---:|
| Last study, no Sun | 5 | 79 |
| New, no Sun | 6 | 61 |
| Last study, Sun heading | 8 | 94 |
| New without missing relief, Sun heading | 4 | 7 |
| New, Sun heading | 1 | 9 |

The rank improves with or without the missing relief, so this does not confirm that missing relief was the reason for the earlier failure. From twelve photographs drawn at random the site came first among eleven in 49 of 200 draws with the missing relief and in 20 without. Guessing would give 18.

**Surveyor 3 and 7** (one [panorama](https://www.planetary.org/articles/0856) each, assembled by Philip Stooke, no Sun heading). Surveyor 7 ranks 80th of 201 with the new matcher and 41st with the older one. Surveyor 3 ranks 27th and 49th of 61. Neither is first among eleven.

We looked for the reason after these scores were known.

- On a grid of 50 m, no place within 1.5 km of Surveyor 7 fits the skyline better than 0.35 degrees, with heading and tilt free and a width of 350 to 365 degrees. The matcher expects 0.04 degrees plus the errors of the map ([surveyor_near.py](surveyor_near.py)). The panoramas were assembled from many small frames, and we found no description of how the tilt of the camera was removed.
- With an error of 0.3 degrees allowed for the skyline in the photographs, Surveyor 7 comes first of eleven and second of 201 with either matcher. Surveyor 3 stays near the bottom ([surveyor_loose.py](surveyor_loose.py)). This was tried after the result was known and is no test.

## Checks

- A [second program](audit.py) recomputed all 3,828 simulated decisions, the output multipliers and the ranks of the landing sites. The frozen files are unchanged and no scores are tied. ([Output](audit.txt))
- Test stations at the pole lie at least 27 km from stations of the other splits. The six other test places lie at least 139 km from every earlier place.
- With the candidates in reverse order, all 33 drives of three blocks keep their choices. The search is approximate, and scores of the new matcher change by up to 0.8 log units.
- When these drives are compared with the map of another block, so that no candidate is right, the place with the same number wins 7 of 33 times (older matcher 5). Even numbers come from hollows, and guessing within the same kind of ground would give 6.

## Limits

- The simulations share one renderer for ground, light and film.
- The model of the missing relief is Gaussian. On development ground it fits the skyline less well in hollows, where the wall of a small crater often forms the horizon.
- The matcher must be told the height of the camera.
- At low Sun the matcher computes from the map alone where the highest lit ground should appear. A rise that the map lacks changes that edge as well. A first attempt to include this did not help on development ground.

## Next step

The Apollo gain needs film that no study here has used. The error of the skyline in the photographs should become unknown like the roughness of the missing relief, since the Surveyor panoramas show what happens when it is much larger than assumed. For drives, the odometry of a rover would tie the headings of its photographs together. With true headings the count rises from 96 to 104.
