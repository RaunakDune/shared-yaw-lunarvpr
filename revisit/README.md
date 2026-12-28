# Terrain and earlier photographs together

A terrain map covers every place on the Moon but shows only its shape. Photographs from an earlier visit show much more, but only of places where somebody has been. This study adds the two kinds of evidence. The method and its [plan](plan.md) were made on simulation alone and [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/79bfc78) before the test ground was built.

- **Simulation.** From six photographs the combined method identified 127 of 132 new places. The terrain matcher alone identified 92, and the earlier photographs alone 122.
- **Partial coverage.** When only half of the places had been photographed before, it identified 112. Terrain alone stayed at 92 and photographs alone fell to 66.
- **Real film.** On Apollo photographs the combination gained nothing over terrain. The image network was trained on simulated photographs, and its scores cannot be trusted on film.

![Share of places identified by terrain, by earlier photographs and by both, on simulated ground and on Apollo film, with 95% intervals](revisit.svg)

Panels a and b use six photographs. In panel c the single photographs are the planned test, and the panoramas were scored after it.

## Method

1. **Terrain.** The matcher for [relief missing from the map](../hidden_ground/README.md), unchanged.
2. **Earlier photographs.** SALAD, a published image descriptor, with the last four blocks of its network tuned on 10,584 simulated pairs of visits ([globals_ft.py](globals_ft.py)). All new photographs of a linked group share one heading. For each heading they are compared only with earlier photographs taken in about the same direction ([heading.py](heading.py)).
3. **Sum.** Each search gives a log likelihood ratio for every candidate place. Both are multiplied by a factor from calibration ground and added. A place without earlier photographs has the ratio one ([fuse.py](fuse.py)).

A second version runs both searches at once, so that terrain and photographs must agree on the heading ([both.py](both.py)).

## Simulated test

Two visits to the same ground share craters, rocks and brightness. The new camera stands up to 20 m from the old one, and the Sun is that of the same hours, of a neighboring day or of any time. Every place has ten wrong candidates at least 600 m away. Half of the 132 places lie on new mare ground and half in six Artemis candidate regions that no training used. Values are correct first choices and log loss in bits.

| Method | All places have earlier photographs | A random half has them | All but the right place |
|---|---:|---:|---:|
| Terrain | 92 (1.32) | 92 (1.32) | 92 (1.32) |
| SALAD as published | 83 | | |
| Tuned SALAD | 124 (0.44) | 58 (2.04) | 118 (0.50) |
| Tuned SALAD, one heading | 122 (0.42) | 66 (1.79) | 110 (0.60) |
| **Combined, two searches** | **127 (0.35)** | **112 (0.83)** | **121 (0.37)** |
| Combined, one search | 126 (0.31) | 115 (0.73) | 118 (0.51) |

| Comparison | Accuracy, points | Corrected / broken | Supported |
|---|---:|---:|---|
| Combined against terrain, all places (primary) | +26.5 (+19.7 to +34.1) | 36 / 1 | yes |
| Combined against photographs, half of the places (primary) | +34.8 (+26.5 to +43.2) | 48 / 2 | yes |
| Combined against photographs, all places | +3.8 (0.0 to +7.6) | 6 / 1 | no |
| Combined against terrain, half of the places | +15.2 (+9.1 to +21.2) | 21 / 1 | yes |
| Combined against terrain, all but the right place (no loss) | +22.0 (+15.2 to +29.5) | 30 / 1 | yes |
| One search against two, all places | -0.8 (-2.3 to 0.0) | 0 / 1 | no |

Intervals are 95% from resampled stations. ([Summary](test.csv), [paired intervals](test_paired.csv), [decisions](decisions_six.csv))

- **Sun.** With the Sun of any other time the combined method identified 37 of 39 places and tuned SALAD with one heading 35. SALAD as published identified 14.
- **Ground.** It identified 65 of 66 places in the Artemis regions, 32 of 33 on rolling mare and 30 of 33 on flat mare.
- **Three photographs** gave 126 of 132, against 81 for terrain and 123 for photographs alone.
- **The right place without photographs** is still found, because all ten wrong places have photographs that do not match. A real search with thousands of unvisited candidates would gain less from this.
- **One heading** did not help when every place had photographs (122 against 124). With half of the places it corrected eight decisions and broke none.
- **Position.** The search with both does not locate the camera better within the right place. The median error is 20 m with and without photographs.

**Camera height.** Both simulated visits to a place used the same camera height, while the wrong places had others. A network could learn that. [control.py](control.py) drew the height of the new visit again and left everything else as it was. Tuned SALAD fell from 124 to 118 places and the combined method from 127 to 124. Terrain alone identified 93. The conclusions hold, but the first numbers are slightly too good. ([Side by side](control.csv))

## Apollo film

**Single photographs, planned test.** The new photographs are 46 sets of documentation photographs from the [last study](../new_film/README.md), and the earlier photographs are the panoramas at the same stations. Six random photographs identified the station in 22.0% of the choices with terrain, 17.1% with photographs and 23.2% with both. The difference between both and terrain is 1.3 points (-7.1 to 9.5). With all photographs of a set terrain identified 11 stations and the combined method 7. More than half of these photographs show no sky, and many show equipment that the simulation does not contain.

**Panoramas, after the test.** [pans.py](pans.py) takes each of 60 known Apollo 15 to 17 panoramas as the new visit and all others as earlier photographs. For 43 of them another panorama exists at the same station. There terrain identified 35, photographs 19 and both 31. For the 17 without one the combined method fell from 15 to 6. Its factors come from simulation, and on film they trust the photographs far too much.

The tuned network still does better on film than the published one. By rank alone it put the right station first for 26 of the 43 panoramas, against 19 with SALAD as published ([pan_pub.py](pan_pub.py)). Guessing would find about 4.

## Attempts left out

- **Local features.** SuperPoint matches join two visits only when the cameras stand within about 5 m.
- **A plan view of the ground.** Drawing both visits from above and comparing them offset by offset did not help to choose the place. With the place known it located the camera to within 2 m at 13 of 55 development stations, 12 of them with cameras less than 7 m apart ([plan_view.py](plan_view.py), [pair_net.py](pair_net.py)).

## Limits

- The gain is shown on simulated photographs only.
- Every new camera stood within 20 m of the old one, and candidates were at least 600 m apart.
- The simulation has no footprints, tracks or equipment.
- The single Apollo photographs and the panoramas were mostly taken during the same stop.

## Files

| File | Content |
|---|---|
| [plan.md](plan.md), [freeze.sha256](freeze.sha256) | protocol and hashes |
| [visits.py](visits.py), [ground.py](ground.py), [choose.py](choose.py), [blocks.json](blocks.json) | simulated visits and their ground |
| [globals_ft.py](globals_ft.py), [globals.py](globals.py), [heading.py](heading.py) | tuned descriptor and shared heading |
| [both.py](both.py), [facts.py](facts.py), [fuse.py](fuse.py), [fit.py](fit.py), [config.json](config.json) | searches, sum and factors |
| [test.sh](test.sh), [report.py](report.py), [report.txt](report.txt) | test and results |
| [clean_film.py](clean_film.py), [film_cos.py](film_cos.py), [film_both.py](film_both.py), [film_report.py](film_report.py), [film.csv](film.csv) | planned test on film |
| [pans.py](pans.py), [pan_cos.py](pan_cos.py), [pan_pub.py](pan_pub.py), [panoramas.csv](panoramas.csv) | Apollo panoramas, after the test |
| [control.py](control.py), [control_report.py](control_report.py), [control.csv](control.csv) | control with another camera height |
| [audit.py](audit.py), [audit.txt](audit.txt) | check with a second program |

The network weights are too large for this repository. [networks.sha256](networks.sha256) lists their hashes.
