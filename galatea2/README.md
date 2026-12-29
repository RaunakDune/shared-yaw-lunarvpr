# Galatea2

Galatea2 identifies a place on the Moon from two kinds of evidence: a terrain map, and photographs that somebody took there before. It is the combined matcher of the [last study](../revisit/README.md) with three changes. Its image network is trained on simulated photographs that look like Apollo film, it knows when a photograph shows no sky, and it weighs every photograph by how much it can tell. Everything was fitted on simulation and [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/3b7d7be) before the test ground was built.

- **Simulation.** From six documentation photographs it identified 84% of 132 new places. Terrain alone identified 56% and the earlier combination 65%.
- **Apollo documentation film.** From six photographs it identified the station in 38% of the choices, against 22% for terrain and 23% for the earlier combination. Both intervals exclude zero.
- **Where the gain on film comes from.** Mostly from the rule for photographs without sky. Terrain with that rule alone reaches 34%, and the images add 4 points with an interval from -6 to 14.
- **Apollo panoramas.** 50 of 60, the same as terrain alone. The earlier combination had fallen to 39.

This film had been scored in the last study, and that result led to this one. No setting was chosen by a score on film, but film that nobody has scored would be a stronger test.

![Share of places identified from six photographs by terrain, the earlier pipeline, the new images and Galatea2, on simulation and on Apollo film, with 95% intervals](galatea2.svg)

## Photographs like Apollo film

![Four rows of simulated photographs with footprints, astronauts, a rover, instruments and long shadows](pictures.jpg)

*Simulated photographs of development ground. Rows 1 and 3 are documentation photographs, rows 2 and 4 are panoramas.*

[film_visits.py](film_visits.py) renders two visits to a place on the ground and in the light of the last study. The old visit is a hand-held panorama. The new one is another panorama or a set of documentation photographs, which follow the published distances of the Apollo procedures: 11 feet along the shadows, 7 feet across them, about 15 feet with the horizon in view. More than half of them show no sky.

- **Equipment** ([props.py](props.py)): lander, rover, astronauts, instruments with cables, flag and tools, with their shadows. It looks alike at every place of a block, so it cannot tell places apart.
- **Traces**: footprints and paired wheel tracks, pressed into the ground.
- **Film**: exposure by hand, film curve, halation, grain, focus, stray light, dust and scan.
- **Camera height**: drawn for every visit, and the matcher is told 1.55 m for all. The last study had used one height for both visits.

All ranges are round numbers or published dimensions. None was fitted to Apollo photographs.

## Method

1. **Sky rule** ([sky.py](sky.py)). The skyline program marks a line in every photograph, even where the camera looks at the ground. A logistic rule on twelve facts about the line and the brightness around it decides for every column whether the line is the skyline. On development blocks left out of its fit it kept at most 2.7% of the photographs without a skyline and 83 to 94% of the others ([figures](sky.txt)).
2. **Terrain.** The matcher for [relief missing from the map](../hidden_ground/README.md), unchanged, on the columns that pass.
3. **Images** ([train.py](train.py)). SALAD, a published image descriptor, tuned further on 12,096 new film-like pairs of visits and the 10,584 clean pairs of the last study. The network also gives every new photograph a weight between 0 and 2. Two networks, at 224 and 322 pixels, are averaged.
4. **Sum** ([galatea2.py](galatea2.py)). Photographs of a linked group share one heading, as before. The log scores of terrain and images are multiplied by factors that depend on the number of photographs and added.

## Simulated test

132 new stations, half of them in six Artemis candidate regions that no training used. Each has ten wrong candidates at least 600 m away. Values are correct first choices from six photographs and log loss in bits. For documentation photographs they are means over 40 random choices of six.

| Method | Documents, all places have old photographs | A random half has them | Panoramas, all | Half |
|---|---:|---:|---:|---:|
| Terrain | 73.3 (2.13) | 73.3 (2.13) | 106 (0.94) | 106 (0.94) |
| Terrain, sky rule | 76.8 (1.91) | 76.8 (1.91) | 106 (0.95) | 106 (0.95) |
| Earlier images | 71.1 (2.65) | 12.2 (5.63) | 115 (0.64) | 50 (2.37) |
| Earlier pipeline | 86.0 (1.83) | 55.9 (3.87) | 126 (0.13) | 111 (0.65) |
| New images | 100.4 (1.04) | 37.9 (2.92) | 117 (0.47) | 52 (2.35) |
| **Galatea2** | **110.5 (0.76)** | **83.2 (1.80)** | **128 (0.14)** | **116 (0.65)** |

| Comparison, documentation photographs | Accuracy, points | Supported |
|---|---:|---|
| Galatea2 against terrain, all places (primary) | +28.2 (+23.0 to +33.4) | yes |
| Galatea2 against the earlier pipeline, all places (primary) | +18.6 (+13.3 to +23.9) | yes |
| Galatea2 against terrain, half of the places | +7.5 (+3.3 to +11.8) | yes |
| Galatea2 against terrain, all but the right place (no loss) | +36.3 (+30.6 to +42.0) | yes |
| Galatea2 against terrain with the sky rule, all places | +25.6 (+20.6 to +30.7) | yes |

- **One photograph** identified 49% of the places, against 20% for terrain. Three gave 74% and all of them 87%.
- **Panoramas.** Galatea2 and the earlier pipeline are equally good (+1.5 points, -1.5 to +5.3).
- **Sun.** With the Sun of any other time Galatea2 identified 71% of the documentation visits, against 93% with the same Sun.
- **Ground.** 82% in the Artemis regions, 84% on rolling mare and 87% on flat mare.

Intervals are 95% from resampled stations. ([Summary](test.csv), [paired intervals](test_paired.csv))

## Apollo film

**Documentation photographs.** 46 sets from 40 stations of Apollo 12 and 14 to 17, 820 photographs, the same random choices of six as in the last study. Guessing would identify 9%.

| Method | Six photographs | All photographs | Log loss, six |
|---|---:|---:|---:|
| Terrain | 22.0% | 11 of 46 | 3.92 |
| Terrain, sky rule | 34.3% | 20 | 2.88 |
| Earlier images | 17.1% | 7 | 5.50 |
| Earlier pipeline | 23.2% | 7 | 5.03 |
| New images | 29.0% | 12 | 3.30 |
| **Galatea2** | **38.3%** | **18** | **3.12** |

| Comparison, six photographs | Points |
|---|---:|
| Galatea2 against terrain | +16.4 (+8.2 to +25.2) |
| Galatea2 against the earlier pipeline | +15.1 (+7.6 to +23.7) |
| Sky rule against terrain without it | +12.3 (+5.3 to +20.8) |
| New images against earlier images | +11.9 (+3.2 to +21.4) |
| Galatea2 against terrain with the sky rule | +4.1 (-6.2 to +14.1) |

- **The sky rule** took the terrain evidence from 365 of the 820 photographs and raised the count with all photographs from 11 to 20.
- **The images help when photographs are few.** Over terrain with the sky rule they add 14.3 points with one photograph (+9.3 to +19.2), 8.8 with three (+1.2 to +16.5), and nothing with all (-4.3, -20.8 to +11.4).
- **The scores are still too confident.** Adding the images raises the log loss from 2.88 to 3.12 bits, and an even guess would have 3.49. A likely reason is that the errors of different photographs agree more on film than in simulation, so that the factors add them up too fast. This was not tested.

**Panoramas.** Each of 60 known Apollo 15 to 17 panoramas against all others of its mission. Galatea2 identified 50, terrain 50, terrain with the sky rule 51 and the earlier pipeline 39. For the 43 with another panorama at the station the counts were 37, 35, 36 and 32. For the other 17 they were 13, 15, 15 and 7. The last study counted 37 for its pipeline, with a program that averaged several old panoramas of a station in another way.

**After the test** the networks were ranked without terrain or factors ([after.py](after.py)). The right station came first for 26 of these 43 panoramas and 19 of 44 documentation sets with the new networks, for 21 and 12 with the earlier one, and for 20 and 15 with SALAD as published. Guessing would find about 4 of each. ([Figures](after.txt))

([Summary](film.csv), [paired intervals](film_paired.csv), [every set](film_cases.csv))

## Limits

- The film is not new. The next test needs photographs that no study here has scored.
- The gain of the images on film is small and not shown for six photographs.
- Old and new Apollo photographs were mostly taken during the same stop, under the same Sun and with the same equipment in view.
- Simulated rocks are smooth mounds, and equipment is built from simple solids.
- Every simulated new visit was centered within 20 m of the old panorama, and candidates were at least 600 m apart.

## Files

| File | Content |
|---|---|
| [plan.md](plan.md), [freeze.sha256](freeze.sha256) | protocol and hashes |
| [film_visits.py](film_visits.py), [props.py](props.py), [ground.py](ground.py), [choose.py](choose.py), [blocks.json](blocks.json) | simulated visits, equipment and ground |
| [sky.py](sky.py), [sky.json](sky.json) | rule for photographs without sky |
| [train.py](train.py), [describe.py](describe.py) | image networks |
| [terrain_g2.py](terrain_g2.py), [galatea2.py](galatea2.py), [galatea2.json](galatea2.json) | terrain evidence, sum and its factors |
| [film_match.py](film_match.py), [film_describe.py](film_describe.py) | Apollo film |
| [report.py](report.py), [report.txt](report.txt) | tables |
| [audit.py](audit.py), [audit.txt](audit.txt) | checks with a second program |

[test.sh](test.sh) runs the test, and [render_train.sh](render_train.sh) renders the training pairs. The programs need the environment variables of the last study and `REVISIT`. The trained networks are too large for the repository. [networks.sha256](networks.sha256) holds their hashes.
