# Terrain and earlier photographs together

Written after development and calibration on simulated ground, before any test ground was built and before any photograph of this study was compared with Apollo film.

## Question

The matchers of the earlier studies compare new photographs with a terrain map. The [image retrieval](https://github.com/RaunakDune/galatea-lunar-vpr) work compares them with photographs from an earlier visit. Does one search that uses both identify more places than either alone?

## Simulated visits

[visits.py](visits.py) renders two visits to every station. They share craters, rocks and the brightness pattern of the ground.

- The **old visit** takes a full turn of 8 to 12 photographs. Its position, attitude and Sun are known.
- The **new visit** stands up to 20 m away, uniform in distance, with the camera 1.0 to 1.8 m above the ground. It takes 8 to 12 photographs, a full turn in 70% of the cases. Its heading is unknown, and the matcher knows its position to within 50 m from the start.
- The **Sun** of the new visit is one of three kinds with equal chance: within 1.5 degrees of the old one, that of a neighboring day (6 to 24 degrees away), or that of any hour.

Ground, maps, light, film and cameras are those of the [last simulated study](../hidden_ground/README.md). Each block has 11 stations at least 600 m apart, and the other ten are the wrong candidates.

| Blocks | Ground | Use |
|---|---|---|
| 701 to 706, 711 to 713, 721 to 726, 731 to 733 | mare, rolling mare and polar regions of the earlier development | 10,584 training pairs at random places, and 99 development stations on 701 to 713 |
| 741 to 744, 751 to 753 | calibration regions of the earlier study | factors of the scores, 77 stations |
| 901 to 906 | six new places drawn by [choose.py](choose.py), at least 100 km from every earlier one, three mare and three rolling | test, 66 stations |
| 911 to 916 | the six Artemis test regions with new stations | test, 66 stations |

## Method

**Terrain.** The matcher for relief missing from the map, as [frozen](../hidden_ground/plan.md) in the last study.

**Whole photographs.** SALAD on DINOv2, with its last four blocks tuned on the training pairs ([globals_ft.py](globals_ft.py)).

**One heading** ([heading.py](heading.py)). All photographs of a linked group turn together. For a given heading each new photograph is compared only with old ones taken in about the same direction. The log likelihood ratio of a place for that heading is a times the mean of (cosine less c for every 30 degrees beyond 15, less b).

**One search** ([both.py](both.py)). The image term of a place is added to its terrain score for every heading before the matcher takes its mean over headings and positions. Terrain and photographs must agree on one heading. A place without old photographs has the likelihood ratio one.

## State at the freeze

Correct first choices, and log loss in bits after the output factors. Six photographs, sparse links. The development columns use factors fitted on the same stations. The descriptor was trained on other places in the development regions and has never seen the calibration regions.

| Method | Develop (99), all | Half | Calibrate (77), all | Half |
|---|---:|---:|---:|---:|
| terrain | 64, 1.63 | 64, 1.63 | 45, 1.76 | 45, 1.76 |
| descriptor | 86, 0.54 | 36, 2.28 | 71, 0.42 | 31, 2.02 |
| images | 90, 0.38 | 37, 2.12 | 73, 0.29 | 36, 1.69 |
| **separate** | 90, 0.34 | 69, 1.19 | 75, 0.21 | 60, 0.91 |
| joint | 93, 0.30 | 73, 1.12 | 74, 0.23 | 60, 0.89 |

SALAD as published identified 48 of the 99 development stations.

The two ways to combine the evidence are close. Over both sets of stations and all three kinds of lists the separate search has the lower log loss (0.53 against 0.56 bits with six photographs, 0.73 against 0.81 with three, 0.53 against 0.58 when every photograph has its own heading). **The separate search is therefore the proposed method**, and the joint search is reported beside it.

The descriptor was tuned in two rounds: 1,500 steps from the published weights, with batches of 12 places from anywhere, then 2,000 steps in which three of four batches came from one block. All settings are in [config.json](config.json).

## Left out

A **plan view** was tried and left out ([plan_view.py](plan_view.py), [pair_net.py](pair_net.py)). The ground of both visits is drawn from above on the slope that the map gives, and two small networks score every offset within 22 m and every heading. On development stations it did not help to choose the place, because wrong places also offered convincing alignments. With the place known it found the camera to within 2 m at 13 of 55 stations. Twelve of these were among the 25 whose cameras stood less than 7 m apart.

Matches of local features (SuperPoint with LightGlue or mutual nearest neighbors) worked for cameras up to about 5 m apart and failed beyond that, also under the same Sun.

## Comparisons

| Name | Score of a place |
|---|---|
| terrain | terrain alone |
| published | SALAD as published, largest cosine to any old photograph |
| descriptor | tuned SALAD, largest cosine to any old photograph |
| images | tuned SALAD under one heading |
| separate | terrain and images, each searched alone, scores added |
| joint | terrain and images in one search |

Factors of every method are fitted on the calibration stations for the smallest log loss over three kinds of candidate lists: all places have old photographs, a random half has them, and every place but the right one has them.

## Test

132 stations, six photographs with sparse links as in the earlier studies. Old photographs exist for all candidates unless stated.

1. **Primary.** Separate identifies more places than terrain alone when all places have old photographs, and more than images alone when a random half has them. Each is supported if the 95% interval of the paired difference lies above zero (20,000 resamples of the stations within blocks).
2. Separate against images when all places have old photographs. Development and calibration gained 2 places of 176, so 132 stations will probably not settle this.
3. Joint against separate.
4. Every place but the right one has old photographs: separate must not lose more than five points against terrain.
5. Three photographs instead of six. Results by change of the Sun, distance and ground.

## Apollo

New photographs are the sets of the [last study](../new_film/README.md) with at least three photographs. Old photographs are the panoramas that earlier studies used at the same stations. Every new photograph has its own position and heading. Candidates are all listed stations of the mission. Apollo 11 is left out because it has one station.

Outcomes are the chance that six random photographs identify the station, and the stations identified from all photographs, for terrain, images, separate and joint, with resampled stations. Networks and factors come from simulation alone. The factors are those for photographs that share nothing but the place.

The panoramas and the new photographs were mostly taken during the same stop. The Sun is the same, and equipment and tracks appear in both. This test asks whether networks trained on simulation work on film. It does not ask whether a place can be recognized after months.

Every result is reported whatever its sign. Nothing is changed after the first test score.
