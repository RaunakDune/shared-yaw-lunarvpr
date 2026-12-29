# A more cautious image score for Galatea2

[Galatea2](../galatea2/README.md) identifies a place on the Moon from a terrain map and from photographs that somebody took there before. On Apollo film its image score became too sure of itself when many photographs agreed. This study replaces that score, fits the new one on simulation alone and tests it on photographs that no study here had used. Networks and terrain matcher are unchanged. The plan was [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/4a703bb) before the tests.

- **Unused Apollo film.** 38 sets of photographs were taken from the moving rover between two stations, so no known station is right. The old score still gave one of them a chance of 86%. The new score gives 46%, where 50% says nothing.
- **Known Apollo film.** With all photographs of a set the log loss of Galatea2 fell from 4.11 to 2.72 bits. The number of correct stations stayed at 18 of 46.
- **Polar ground.** On 66 new simulated places in the Artemis candidate regions, Galatea2 with the new score identified 84% from six photographs, as before. Terrain alone identified 55%.
- **Laboratory photographs of polar light.** The new score is much better at saying that a sandbox was never photographed before. For the question which of twelve sandboxes it is, it was not better than the old one.

The new score makes Galatea2 more honest about film. It does not make it find more stations there.

![Three panels. Chance given to a known station by photographs taken between stations, log loss of five tests, and share of new simulated places identified, for the old and the new score](cautious.svg)

## Change

The old score gave every place with old photographs one log ratio against a place without any. That number had to answer two questions at once, and it answered the second one badly. They are now answered apart ([cautious.py](cautious.py)).

1. **Which of the photographed places is it?** Photographs of one visit share errors, so their evidence is divided by 1 + k (n - 1) and cannot exceed that of 1/k independent photographs. What a photograph has in common with all places is subtracted. Each photograph has a chance of saying nothing.
2. **Is it one of them at all?** The odds grow with how far the photographs set one place apart from the others.

Nobody knows how well the networks work on real photographs. The numbers were therefore fitted on simulated photographs from good to unrecognizable ([shift.py](shift.py)), five levels with the same weight. The [plan](plan.md) has the details and the [settings](cautious.json) are in one file.

## Results against the plan

| | Primary outcome | Result | Supported |
|---|---|---:|---|
| A | Artemis ground, old photographs at every place: loses at most 5 points of accuracy | -0.9 points (-2.3 to +0.3) | yes |
| B | Artemis ground, old photographs at a random half: identifies more places | +4.7 points (-0.1 to +9.6) | no |
| C | Unused Apollo film, one of the stations or elsewhere: fewer bits | -2.74 bits (-4.35 to -1.49) | yes |
| D | Laboratory, other side, which of twelve: fewer bits | +0.13 bits (-0.10 to +0.37) | no |

B narrowly misses the rule. The same comparison gave +8.2 points (+3.7 to +12.7) on the 132 test places of the last study, which are no longer new.

## Unused Apollo film

[fresh_sets.py](fresh/fresh_sets.py) lists what the Apollo Lunar Surface Journal has left: 322 photographs in 49 sets after repeats are dropped. A set can come from a station with old panoramas (11 sets) or from the way between two stops (38 sets). Half of the prior is for *elsewhere*. Values are log losses in bits, for the images alone and all photographs of a set.

| | Sets | Old score | New score | Says nothing |
|---|---:|---:|---:|---:|
| At a station | 11 | 4.09 | 3.73 | 4.57 |
| On the way, at least 150 m from a station | 32 | 6.03 | 0.91 | 1.00 |
| Both, each counting half | 43 | 5.06 | 2.32 | 2.79 |

At the 11 stations, which one it is among all listed stations:

| Method, all photographs | Correct of 11 | Bits |
|---|---:|---:|
| Terrain, sky rule | 6 | 2.32 |
| Galatea2 | 7 | 2.60 |
| Galatea2, new score | 7 | 1.75 |

Eleven sets are too few to compare these methods. Many of the photographs are close views of one boulder.

**Why the old score failed.** It took a high similarity as a sign of a known place. To the networks all real photographs look more alike than simulated ones. The largest cosine with the old photographs of a wrong place was 0.30 on average in simulation, 0.41 on known film, 0.51 on photographs from the moving rover and 0.52 in the laboratory ([figures](after.txt)). The old threshold was 0.42.

## Known Apollo film

The 46 documentation sets and 60 panoramas of the last study, scored again.

| | Terrain, sky rule | Galatea2 | Galatea2, new score |
|---|---:|---:|---:|
| Documentation, six photographs | 15.8 (2.88) | 17.6 (3.12) | 16.0 (2.69) |
| Documentation, all photographs | 20 (2.78) | 18 (4.11) | 18 (2.72) |
| Panoramas, six photographs | 51 (0.63) | 50 (0.88) | 49 (0.59) |

Correct stations and log loss in bits. The old photographs now lower the log loss a little below that of terrain alone. They do not raise the number of correct stations.

## New places in the Artemis candidate regions

66 new stations, documentation photographs, six at a time, in the six test regions of the earlier studies. Two of the stations lie closer than 100 m to one of an earlier study, the median distance is 509 m.

| Old photographs | Terrain, sky rule | Galatea2 | Galatea2, new score |
|---|---:|---:|---:|
| At every place | 36.4 (1.93) | 55.8 (0.69) | 55.2 (0.75) |
| At a random half | 36.4 (1.93) | 41.1 (1.73) | 44.2 (1.42) |
| Everywhere but at the right place | 36.4 (1.93) | 62.3 (0.30) | 32.9 (1.90) |

- **Changed look.** When tone, sharpness and framing of the photographs change, the new score identifies 39.9 places with old photographs at half of them, the old score 32.3 (+11.5 points, +5.4 to +17.6).
- **Panoramas.** 66 of 66 with the new score and 65 with the old one, terrain 52.
- **A cost.** If every place but the right one has old photographs, the old score did very well, because it leaned toward *elsewhere*. The new one falls 5 points behind terrain (-8.5 to -2.3).

## Laboratory photographs of polar light

We know of no photographs from the ground of the south polar regions that could serve here. The [POLAR stereo dataset](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/) of NASA Ames shows twelve sandboxes with rocks and craters under one low lamp in a dark room. A new visit has another direction of the lamp or also another side of the camera. Images alone, six pictures.

| | Sandboxes found | Which one, old | new | One of them or elsewhere, old | new | Says nothing |
|---|---:|---:|---:|---:|---:|---:|
| Other light | 58% | 1.75 | 2.27 | 5.11 | 2.25 | 2.79 |
| Other side | 38% | 2.66 | 2.79 | 5.14 | 2.52 | 2.79 |

Guessing finds 8%. For the question which one, the new score is too modest here.

**The published network is better in the laboratory.** SALAD as published, without any training of ours, found 75% with other light and 52% from the other side ([figures](after.txt)). Training on simulated ground helped on Apollo film and on [Curiosity photographs](../mars/README.md) and hurt here. This comparison was made after the tests.

## Checks and limits

- A [second program](audit.py) computed 2,642 decisions again from the cosines and agreed to within 0.0001 bits. It also found none of the fresh photographs in a set, result or figure of an earlier study ([protocol](audit.txt)).
- The frozen program stopped on the fresh film because of a negative random seed. [score_fresh.py](score_fresh.py) runs the same code with the absolute value.
- The positions on the way are known only as the straight line between two stops.
- The change was prompted by the result of the last study on the known film. The fresh film, the new ground and the laboratory pictures had no part in it.
- With old photographs at a single place only, the second question gets the same answer whatever the photographs show.

## Files

[Plan](plan.md), [settings](cautious.json), tests: [fresh film](fresh.txt), [known film](film.txt), [new Artemis ground](polar.txt), [laboratory](lab.txt), [test ground of the last study](known.txt), [comparison of laws](choose.txt), [calibration](calibrate.txt), [hashes](freeze.sha256)

`bash polar.sh ground`, `render`, `prepare`, `terrain` and `images` build and match the new ground. `bash test.sh fresh`, `lab`, `film`, `known` and `report` run the other tests with the networks of Galatea2. Journal captions, photographs and the laboratory pictures are not in the repository. The POLAR dataset states no license.
