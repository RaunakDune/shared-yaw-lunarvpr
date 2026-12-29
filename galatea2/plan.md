# Galatea2: terrain and photographs that look like Apollo film

Written after development and calibration on simulated ground, before any test ground was built and before any score on Apollo film was computed with the new networks.

## Question

The [last study](../revisit/README.md) joined a terrain matcher with photographs from an earlier visit. It worked on clean simulated panoramas and gained nothing on Apollo film. Its simulation had no equipment, no footprints and no film, and all its cameras saw the horizon. Does the same idea work when the simulated photographs contain these things, and does it then help on film?

**The film is not new.** The 46 sets of documentation photographs and the 60 panoramas are those of the last study, and their first result is the reason for this one. No setting was chosen or changed by a score on film. A gain on them would still be weaker evidence than a gain on film that nobody has scored.

## Simulated visits

[film_visits.py](film_visits.py) renders two visits to every station with the ground, the light and the maps of the last study.

- **Old visit.** A panorama of 8 to 20 photographs, a full turn in 70% of the cases, by a person who holds the camera 1.35 to 1.7 m above the ground.
- **New visit, documents.** Two to four sampling spots within some 5 m of a point up to 20 m from the panorama, with three to seven photographs each. They follow the published procedure of the Apollo crews: from 11 feet along the shadows, twice from 7 feet across them, from about 15 feet with the horizon or the vehicle in view, and once more at the end. More than half of these photographs show no sky.
- **New visit, panorama.** A second panorama like the first, up to 20 m away.
- **Camera height.** Every visit draws its own. The matcher is told 1.55 m for all of them, so that the height cannot tell one place from another.
- **Sun.** Within 1.5 degrees of the old one, that of a neighboring day or that of any hour, one third each.
- **Equipment** ([props.py](props.py)). A lander, a rover, astronauts, instruments with cables, a flag, tools and boxes with their shadows. Those of one block look alike at every place. They stay between the visits, move or disappear.
- **Traces.** Footprints and paired wheel tracks, pressed into the ground in cells of 1 cm. The later visit finds more of them.
- **Film.** Exposure by hand, a film curve with toe and shoulder, halation, grain, focus, falling light toward the corners, stray light, dust and the scan.

All ranges are round numbers or published dimensions. None was fitted to Apollo photographs.

| Blocks | Ground | Use |
|---|---|---|
| 701 to 706, 711 to 713, 721 to 726, 731 to 733 | development regions of the last study | 12,096 training pairs at random places, and 77 development stations on seven of the blocks |
| 741 to 744, 751 to 753 | calibration regions of the last study | all factors, 77 stations |
| 921 to 926 | six new places drawn by [choose.py](choose.py), at least 100 km from every earlier one, three mare and three rolling | test, 66 stations |
| 931 to 936 | the six Artemis test regions with new stations | test, 66 stations |

Every station is rendered twice, once with documentation photographs and once with a new panorama. The other ten stations of the block are the wrong candidates.

## Method

**Sky rule** ([sky.py](sky.py)). The skyline program always marks a line. In a photograph without sky it follows the border of the picture or a shadow. A logistic rule with twelve facts about the line and the brightness around it gives every column the chance that the line is the skyline. Columns below one half are dropped, and a photograph with fewer than 24 columns left gives no terrain evidence. The rule was fitted on 1,216 development photographs with a known skyline. On blocks left out of the fit it kept at most 2.7% of the photographs without a skyline and 83 to 94% of the others.

**Terrain.** The matcher for [relief missing from the map](../hidden_ground/README.md), unchanged.

**Earlier photographs** ([train.py](train.py)). SALAD on DINOv2 with its last four blocks tuned further, from the weights of the last study. Three quarters of the training batches are film-like pairs and one quarter are the clean pairs of the last study. The network also learns a weight between 0 and 2 for every new photograph, which says how much the photograph can tell. Two networks were trained and the cosines and weights of both are averaged: one at 224 pixels (5,000 steps, 12 places in a batch) and one at 322 pixels (3,500 steps with 8 places, then 750 more at a lower rate). On development ground a pair had a lower log loss than either network alone, and the last 750 steps lowered it a little more.

**One heading** as in the last study: a new photograph is compared with old ones taken in about the same direction, and the headings are averaged with the prior from the Sun network, which is unchanged.

**Galatea2** ([galatea2.py](galatea2.py)) is the sum of the terrain score and the log likelihood ratio of the photographs, each with a factor that depends on the number of photographs. A place without old photographs has the ratio one.

## State at the freeze

Calibration stations (77), six photographs, old photographs at every place or at a random half. Correct first choices and log loss in bits. Factors of the new parts were fitted on these stations. Networks and sky rule have never seen them.

| Method | Documents, all | Half | Panorama, all | Half |
|---|---:|---:|---:|---:|
| terrain | 33.7, 2.40 | 33.7, 2.40 | 55, 1.39 | 55, 1.39 |
| terrain, sky rule | 38.4, 2.20 | 38.4, 2.20 | 56, 1.40 | 56, 1.40 |
| earlier images | 40.7, 2.60 | 7.8, 5.56 | 68, 0.60 | 28, 2.62 |
| earlier pipeline | 48.5, 1.95 | 30.6, 4.13 | 75, 0.21 | 63, 1.03 |
| new images | 66.7, 0.67 | 23.1, 2.68 | 72, 0.43 | 25, 2.50 |
| **Galatea2** | 69.8, 0.46 | 47.1, 1.77 | 74, 0.11 | 63, 0.95 |

On panoramas the earlier pipeline was already as good as Galatea2, so the test will probably show no difference there. When every place but the right one has old photographs of a new documentation visit, the earlier pipeline identified 73.7 and Galatea2 69.5. All settings are in [galatea2.json](galatea2.json) and [sky.json](sky.json).

## Test

Methods compared on the same photographs, maps and candidates:

| Name | Score of a place |
|---|---|
| terrain | terrain matcher of the last study, every marked line used |
| terrain, sky rule | the same with the lines that the sky rule accepts |
| earlier images, earlier pipeline | network, factors and sum of the last study |
| new images | the new networks alone |
| Galatea2 | terrain with the sky rule and new images |

Outcomes are correct first choices, where a tie counts as a miss, and the log loss in bits. For documentation photographs, results with one, three and six photographs are means over 40 random choices for each station, the same for all methods. Panoramas use six linked photographs with sparse links.

1. **Primary, simulation.** Documentation photographs, six at a time, all places have old photographs: Galatea2 identifies more places than terrain, and more than the earlier pipeline. Each is supported if the 95% interval of the paired difference lies above zero (20,000 resamples of the stations within blocks).
2. A random half of the places has old photographs, or all but the right one. In the second case Galatea2 must not lose more than five points against terrain.
3. Panoramas, the same comparisons.
4. One, three and all photographs. Results by ground, change of the Sun and distance.

**Apollo film** ([film_match.py](film_match.py), [film_describe.py](film_describe.py)). The 46 sets with the photographs that the last study scored, against the old panoramas at the stations of the mission, and the 60 panoramas of Apollo 15 to 17, each against all others of its mission.

5. **Main question on film.** Documentation photographs, six at a time, the same 200 random choices as in the last study: Galatea2 against terrain, and against the earlier pipeline. Intervals come from 20,000 resamples of the stations with their sets.
6. All photographs of each set. Panoramas, where the earlier pipeline had lost four places against terrain.

A dry run on the eight Apollo 12 sets checked that the program repeats the terrain tables of the last study. It printed no score.

Every result is reported whatever its sign. Nothing is changed after the first test score.
