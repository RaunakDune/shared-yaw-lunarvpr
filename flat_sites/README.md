# Can nearby craters and slopes identify a flat site?

The [last study](../measured_focal/README.md) left the flat landing sites of Apollo 11 and 12 as the main failure of the skyline methods. About half of the skyline predicted there comes from ground nearer than 0.9 km, so it changes when the camera moves by tens of meters, and earlier studies predicted it only at one listed coordinate. Here a new matcher also searches the camera position within 60 m. It was developed on simulated mare ground. The [plan](plan.md), settings and code were [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/fd81fe9) before the test ground was generated and before the matcher compared an Apollo panorama with a map.

- **Simulated mare.** The position search identified 103 of 110 new panoramas. It identified 91 without the ground nearer than 500 m, and 95 at the listed coordinate alone. With six views it got 89, against 73 for the soft solver of the earlier study.
- **Apollo 11 and 12.** It identified 4 of 12 panoramas, against 3 at the listed coordinate. Guessing gives about one. The gain on simulation did not carry over.
- **Hilly film.** On the 52 known Apollo 15 to 17 panoramas it identified 48, the same as at the listed coordinate.

![Stations identified on simulated mare and on Apollo film, and camera positions found at Apollo 11](flat.svg)

## Simulated mare

Ten new regions with eleven sites each. A lander and equipment stand in the frames, and the listed coordinate of a site is up to 50 m off. Intervals are 95% from resampled sites.

| Method, equipment in view | Views | Correct /110 | Bits | Brier |
|---|---|---:|---:|---:|
| Position search | all | 103 | 0.259 | .074 |
| Listed coordinate | all | 95 | 0.901 | .198 |
| No near ground, position search | all | 91 | 0.912 | .249 |
| Position search | six | 89 | 0.783 | .231 |
| Listed coordinate | six | 81 | 1.461 | .371 |
| No near ground, position search | six | 74 | 1.516 | .419 |
| Soft solver, earlier study | six | 73 | 1.989 | .502 |
| Trajectory filter, earlier study | six | 71 | 2.494 | .503 |

| Primary comparison for the position search | Accuracy, points | Log loss, bits | Corrected / broken | Supported |
|---|---:|---:|---:|---|
| No near ground, all views | +10.9 (+4.5 to +18.2) | -0.653 (-0.882 to -0.438) | 14 / 2 | yes |
| Listed coordinate, all views | +7.3 (+1.8 to +13.6) | -0.641 (-1.007 to -0.322) | 11 / 3 | yes |
| Soft solver, six views | +14.5 (+4.5 to +24.5) | -1.206 (-1.709 to -0.738) | 27 / 11 | yes |

With whole regions resampled the second accuracy interval touches zero (0.0 to +17.3 points) and the log loss intervals still exclude it. Without a lander in view the position search identified 104 of 110. There its accuracy with six views is not clearly above that of the soft solver (93 against 88), and its log loss is lower. All 93 of its predictions above 90% confidence were right with all views. ([Summary](summary.csv), [paired intervals](paired.csv))

## Apollo

The twelve panoramas of Apollo 11 and 12 were scored by other methods in the last study, so this is a replay.

| Film, all views | Panoramas | Listed coordinate | No near ground | Position search |
|---|---:|---:|---:|---:|
| Apollo 11 and 12, flat | 12 | 3 (4.19 bits) | 1 (4.11) | 4 (4.67) |
| Apollo 14 | 9 | 9 (0.03) | 9 (0.09) | 9 (0.00) |
| Apollo 15 and 17, new film | 8 | 7 (0.72) | 6 (1.32) | 6 (1.39) |
| Apollo 15 to 17, known film | 52 | 48 (0.33) | 48 (0.36) | 48 (0.37) |

On Apollo 11 and 12 all three methods have a larger log loss than a uniform guess, which would cost 3.46 bits. The position search is the worst of them, and two of its four predictions above 90% confidence were wrong. On the other film all 58 such predictions were right. With six views it identified 2 of 12, and the soft solver of the last study 3 of 12. ([All counts](apollo_summary.csv), [decisions](apollo.csv))

## Later checks on Apollo 11 and 12

These were made after the test and changed no setting.

**Positions.** The camera stations of Apollo 11 have been [measured from the photographs](https://www.nasa.gov/wp-content/uploads/static/history/alsj/a11/a11PanCameraStationLocs.html). The position found at the true site was 19 to 71 m from them, where the median error on simulation is 11 m. One of the two correct answers on Apollo 11 (Pan 5) puts the camera 71 m from its place, so it may be luck. With the camera placed at the published stations, one of the five panoramas is identified and the mean rank of the true site among eleven is 3.8. At the listed coordinate it is 7.2.

On Apollo 12 the names of six panoramas give a clock position around the lander. The position found lies within 45 degrees of it in four of them. Random directions would do as well about 4% of the time. In those four panoramas the true site ranks first or second, and in the other two seventh and ninth. The ground near the lander therefore seems to carry usable information in some panoramas. ([Output](place.csv)) The [next study](../sun_heading/README.md) compares these positions with photogrammetry and tests the search on new flat film.

**Image links.** On simulation image matches link all views of most panoramas into one group (38 of 44 in the calibration regions). Six of the twelve flat Apollo panoramas have at least three separate groups. When the simulated links were cut into runs of one to four views, the position search fell from 42 to 36 correct of 44 and the listed coordinate from 37 to 35, so most of the advantage was gone. That cut is harsher than the film, with a median of eight groups against two or three, so links may explain only part of the failure. ([Output](unlinked.csv))

**Skylines.** At the true site the measured skyline fits the map about as well on Apollo 11 and 12 (0.06 and 0.04 degrees) as on simulation (0.05). More of it is far off. Columns more than half a degree from the map make up 7 and 10% there and 4% on simulation. Apollo 15 and 17 have 12 and 13% and are still identified, since their horizons have more relief. ([Residuals](residuals.csv))

## Checks

- [audit.py](audit.py) recomputed every decision, log loss and Brier score with separate code. None differed. ([Output](audit.txt))
- [checks.py](checks.py) compares the skylines with double precision and the first pass with direct least squares, and recovers all eleven sites of a region from perfect skylines. ([Output](checks.txt))
- Median slopes of the simulated ground at 10 to 240 m lie within the range of eight real mare terrain models, except for one of four draws that is up to 0.07 degrees flatter. ([Table](slopes.txt))

## Limits

- The twelve flat Apollo panoramas come from three stations, and other methods had been tried on them.
- On simulation the links, the skylines and the map errors are better behaved than on Apollo film, so the simulated accuracy is no forecast for a real site.
- The settings for tilt and map error were tried at few values, and the chosen tilt error is the largest one tried.
- The soft solver was fitted on polar terrain and never searched the position.

## Next step

Broken image links are the one cause we could reproduce on simulation. Shadows and shading can give a photograph a heading without a link to its neighbor, because the Sun's direction is known for every hour of the missions. The next test should join the views by the Sun, developed on simulation with links as sparse as those of Apollo 11 and 12. A fair test would need flat film that has not been scored, and Apollo has little of it left.

Files: [plan](plan.md), [methods](methods.md), [settings](config.json), [simulated decisions](predictions.csv), [paired intervals](paired.csv), [code](locate.py).
