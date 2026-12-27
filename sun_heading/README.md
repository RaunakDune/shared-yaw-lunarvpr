# Does the Sun's direction join the views of a flat site?

The [last study](../flat_sites/README.md) identified flat sites on simulated mare by searching the camera position near each candidate. On Apollo 11 and 12 it failed, and half of those panoramas fall into three or more groups of views that image matches do not join. Here the Sun gives every photograph its own heading. A network finds the Sun's azimuth relative to the camera from shading and shadows, and the mission time gives its azimuth on the ground. The network, settings and [plan](plan.md) were made on simulation alone and [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/64d85d0) before the test ground was rendered and before the network saw an Apollo photograph.

- **Simulated mare, sparse links.** The search with the Sun identified 100 of 110 new panoramas and the search without it 93. Seven decisions were corrected and none broken.
- **New flat film.** On eight Apollo 12 panoramas that no study here had scored, the search with the Sun identified 3 and the search without it 5. The Sun did not help on this test.
- **The earlier search on new flat film.** The search without the Sun is the frozen method of the last study. Five of eight is well above guessing, which gives fewer than one. On Apollo 11 and 12 it had identified 4 of 12.
- **Why the Sun fails on film.** The network's median heading error is 1.4 degrees on simulation and 9.4 degrees at Apollo 12. Most of it is one smooth distortion, which image rotations reveal without a map.

![Panoramas identified with and without the Sun, and the network's error by direction](sun.svg)

## Simulated mare

Ten new regions with eleven sites each. Every sweep is cut into one to six runs whose links are dropped, in addition to links that image matching already misses. Intervals are 95% from resampled sites.

| Method, sparse links | Views | Correct /110 | Bits | Brier |
|---|---|---:|---:|---:|
| Position search, Sun | all | 100 | 0.434 | .121 |
| Position search, no Sun | all | 93 | 0.789 | .215 |
| Listed position, Sun | all | 97 | 0.894 | .195 |
| Listed position, no Sun | all | 83 | 1.550 | .323 |
| Position search, Sun joins the groups only | all | 96 | 0.632 | .168 |
| Position search, Sun turned by 180 degrees | all | 62 | 2.284 | .568 |
| Position search, true headings | all | 102 | 0.348 | .099 |
| Position search, Sun | six | 100 | 0.366 | .104 |
| Position search, no Sun | six | 87 | 1.045 | .273 |

| Primary comparison for the search with the Sun | Accuracy, points | Log loss, bits | Corrected / broken | Supported |
|---|---:|---:|---:|---|
| Same search, no Sun | +6.4 (+2.7 to +10.9) | -0.355 (-0.502 to -0.221) | 7 / 0 | yes |
| Listed position, Sun | +2.7 (-2.7 to +8.2) | -0.460 (-0.944 to -0.101) | 7 / 4 | yes, by log loss |

Resampled regions give the same conclusions. The Sun helps by about as much when the links are not cut (102 against 94), so its value here is not limited to joining groups. If the Sun's azimuth is treated as unknown, so that it can only join the groups, the log loss still falls by 0.157 bits (0.081 to 0.239), but its three additional correct answers could be chance. Knowing the direction adds four more. The headings are nearly as good as true ones (100 against 102). ([Summary](summary.csv), [paired intervals](paired.csv))

## Apollo

The eight new panoramas come from the traverse of the second Apollo 12 excursion and from Middle Crescent crater, 215 to 430 m from the lunar module. Each is compared with ten decoys and, separately, with the other stations of the traverse. The other rows are replays of film that earlier studies scored. Values are correct first choices and log loss in bits, with all views.

| Film | Panoramas | Search, no Sun | Search, Sun | Listed position, no Sun | Listed position, Sun |
|---|---:|---:|---:|---:|---:|
| **New: Apollo 12 traverse, decoys** | 8 | 5 (2.93) | 3 (3.34) | 4 (2.07) | 4 (1.79) |
| **New: Apollo 12 traverse, own stations** | 8 | 6 (1.33) | 4 (1.86) | 6 (1.05) | 4 (1.12) |
| Apollo 11 and 12, flat | 12 | 4 (5.74) | 6 (2.56) | 3 (4.88) | 5 (2.63) |
| Apollo 14 | 9 | 9 (0.00) | 9 (0.00) | 9 (0.01) | 9 (0.01) |
| Apollo 15 and 17, new in an earlier study | 8 | 6 (1.61) | 6 (1.23) | 7 (0.72) | 6 (1.67) |
| Apollo 15 to 17, known | 52 | 48 (0.43) | 49 (0.26) | 48 (0.36) | 49 (0.30) |

**New film.** Two of the five decisions that were right without the Sun became wrong with it, and no wrong one became right. The five come from four of the six stations. With six views the counts are 4 without the Sun and 2 with it.

**Replays.** On Apollo 11 and 12 the Sun raised the count from 4 to 6 of 12 and lowered the log loss from 5.74 to 2.56 bits, where a uniform guess costs 3.46. Over all 89 panoramas the counts are equal (72 and 73) and the log loss falls from 1.43 to 0.91 bits. These replays use film that had been scored before, so they do not outweigh the result on new film. ([All counts](apollo_summary.csv), [decisions](apollo.csv))

## Later checks

These were made after the test and changed no setting.

**Heading error.** Pustynski measured the azimuth of 135 of the Apollo 12 photographs by photogrammetry ([data](https://doi.org/10.17632/hjh2wm3r5k.3)). Against them the network has a median error of 9.4 degrees, and 3% of errors exceed 30 degrees. The error depends on direction. It is small toward the Sun and away from it and reaches about 14 degrees to the sides, always placing the Sun too close to the camera axis. Within a direction the spread is 2 to 7 degrees. The matcher's trust in a heading was set on simulation, where nine errors in ten are below 4 degrees, so it trusted film headings too much. We have not found the cause of the distortion. ([Output](headings.txt))

**Correction without a map.** The distortion also shows in linked photographs, because the Sun headings of two views then disagree with the image rotation between them. One constant per film, chosen so that they agree best, is 14 to 22 degrees on all Apollo film and 0 on simulation. At Apollo 12 it lowers the median error against photogrammetry from 9.4 to 2.5 degrees. ([Constants](bend.csv))

**Scores with corrected headings.** With this correction and an error of 6 degrees, the search with the Sun identified 4 of the 8 new panoramas against decoys (2.18 bits, against 2.93 without the Sun) and 8 of 8 against the other stations of the traverse (6 without the Sun). These counts come after the test and need confirmation. ([Table](again.csv))

**Positions.** Without the Sun, the position found at the true station lies within 20 m of the measured one in five of the eight new panoramas. The photogrammetry also gives the camera positions of the seven Apollo 12 panoramas of the last study. There the position found is right to 4 to 15 m in five, whose true site ranks first or second, and wrong by 46 m in two, which rank seventh and ninth. A random position in the searched disk would lie within 20 m about one time in nine. The search therefore finds real positions on film. ([Output](positions.csv))

## Checks

- [audit.py](audit.py) recomputed every decision, log loss and Brier score with separate code. None differed. ([Output](audit.txt))
- Without the Sun the program repeats the archived scores of the last study exactly ([same.py](same.py)).
- On photographs from the last study's renderer, which it never saw, the network has the same median error of 1.4 degrees. That check did not predict its behavior on film.

## Limits

- Eight panoramas from six stations can show only a large effect. Four of the six stations stand at the rim of a crater, where nearby relief is stronger than on open mare.
- The positions of the new stations were read from a published map, to about 3 m.
- The Sun's azimuth comes from the time of the photograph, so the method needs a clock.
- On simulation the search without the Sun already identifies 93 of 110, against 102 with true headings, so the simulated gain is small. Flat Apollo film is harder than this simulation, and missing links are only part of the reason.

## Next step

Estimate the distortion of the Sun heading from the image rotations of each panorama as part of the method, and develop that on simulated photographs whose light is distorted on purpose. The correction was found on film that has now been scored, so a fair test needs other flat film. Little of it is left from Apollo. Panoramas of later landers at sites with a terrain model, such as Chang'e 3, would also be independent of the Hasselblad cameras.

Files: [plan](plan.md), [methods](methods.md), [settings](config.json), [simulated decisions](predictions.csv), [Apollo decisions](apollo.csv), [paired intervals](paired.csv), [code](joint.py).
