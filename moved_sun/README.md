# Galatea2 when the Sun has moved between two visits

[Galatea2](../galatea2/README.md) joins a terrain map with photographs from an earlier visit. The [last study](../polar_light/README.md) trained image networks on close ground under a moving Sun and proposed to put them into Galatea2 and to fit its numbers again. This study tests the whole pipeline with that proposal and with two networks trained for it. The [plan](plan.md) was [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/eb4e76d) before the test ground was built.

- **The proposal does not help.** With the networks of the last study and numbers fitted again, Galatea2 identified 78.2% of 198 new simulated Artemis stations where the Sun had turned by at least 30 degrees. As it was, it identified 79.4% (-1.2 points, -2.4 to -0.0).
- **Two more networks help a little.** They learned from documentation photographs taken under two different Suns. Added to those of Galatea2, with its numbers unchanged, they raised the share to 81.4% (+2.0 points, +0.9 to +3.3).
- **What it costs.** With Suns as in the earlier studies and on Apollo film the number of identified stations did not change clearly. The log loss rose on both, on film by 0.11 bits. Four networks take twice the time of two.
- **The problem remains.** With the chosen networks, six documentation photographs alone find 86% of the stations if the Sun has turned by less than 30 degrees and 55% if it has turned by more than 120.

![Three panels. Stations found by photographs alone and together with terrain against the turn of the Sun, and the change of the whole pipeline on three tests](moved_sun.svg)

## Results against the plan

Six documentation photographs, old photographs at every place, eleven candidates. The chosen networks are the two of Galatea2 and the two new ones.

| | Primary outcome | Result | Supported |
|---|---|---:|---|
| A | Sun turned, 198 stations: identifies more places | +2.0 points (+0.9 to +3.3) | yes |
| B | The same visits: fewer bits of log loss | -0.06 bits (-0.09 to -0.03) | yes |
| C | Suns as before, 66 stations: loses at most 5 points | -1.5 points (-4.1 to +0.5) | yes |
| D | Known Apollo film, 46 sets: loses at most 5 points | -0.7 points (-1.7 to +0.3) | yes |

Places identified in percent, log loss in bits in brackets:

| | Terrain | Galatea2 as it was | Proposal of the last study | Two new networks alone | Chosen |
|---|---:|---:|---:|---:|---:|
| Sun turned, six photographs | 59.9 (1.78) | 79.4 (0.96) | 78.2 (1.03) | 80.9 (0.91) | 81.4 (0.90) |
| Sun turned, all photographs | 75.3 (1.13) | 87.9 (0.49) | 85.9 (0.54) | 89.9 (0.46) | 89.9 (0.45) |
| Sun turned, six photographs, changed look | 59.9 (1.78) | 68.7 (1.39) | 67.4 (1.44) | 67.5 (1.45) | 69.0 (1.39) |
| Sun turned, six photographs, old ones at half of the places | 59.9 (1.78) | 68.0 (1.46) | 68.1 (1.49) | 68.7 (1.44) | 68.5 (1.44) |
| Sun turned, panorama | 75.8 (1.13) | 95.5 (0.36) | 93.9 (0.40) | 95.5 (0.28) | 95.5 (0.31) |
| Suns as before, six photographs | 60.3 (1.79) | 86.5 (0.67) | 84.6 (0.79) | 83.5 (0.84) | 85.0 (0.73) |
| Apollo film, six photographs | 34.3 (2.88) | 34.9 (2.69) | 34.4 (2.67) | 32.7 (2.91) | 34.2 (2.80) |
| Apollo film, panorama | 85.0 (0.63) | 81.7 (0.59) | 86.7 (0.49) | 83.3 (0.55) | 85.0 (0.57) |

All tests with intervals are in the [report](report.txt), the values in [summary.csv](summary.csv) and [paired.csv](paired.csv).

- **Photographs alone** gained 3.8 points under a turned Sun (+2.3 to +5.3) and lost 4.2 on Apollo film (-9.3 to -0.5). Terrain covers most of the difference in both cases.
- **Log loss** rose by 0.05 bits with the Suns as before (0.00 to +0.11) and by 0.11 on film (+0.04 to +0.19).
- **On Apollo film** old and new photographs come from one landing, so a network for a moving Sun has nothing to gain there. For film the two networks of Galatea2 remain the better choice.

## The proposal of the last study

- **Its networks learned the wrong photographs.** They had seen close ground under a moving Sun, but ordinary documentation photographs only in pairs whose Sun had mostly stayed. On the calibration ground with a turned Sun the four networks were no better than the two of Galatea2 ([table](choose.txt)).
- **The numbers were not the problem.** On calibration ground no new fit lowered the log loss of the whole pipeline. A likely reason is that the fits give much weight to photographs that can hardly be recognized, and such caution costs places when the photographs are good.
- **The turn of the Sun as a known fact did not help either.** The networks do not mistake a wrong place for the right one because its light is similar. The cosine of the right place falls, which a score that knows the turn cannot undo.

## New networks

[turned.py](turned.py) draws both Suns of a simulated visit until their directions differ by at least 30 degrees. It gave 3,024 pairs at new places of the development regions. Two networks learned from 40% such pairs and 60% of the earlier kinds ([train_ms.py](train_ms.py)). On 77 calibration stations with a turned Sun, all documentation photographs of a visit alone found 57 and 52 stations with the new networks and 41 and 42 with those of Galatea2. The choice of four networks and of the numbers was made on calibration ground ([plan](plan.md)).

## Where it still fails

These looks were not planned ([figures](after.txt)). Under a turned Sun the chosen pipeline identified

- 86% if the Sun had turned by 30 to 60 degrees, 81% for 60 to 120 and 73% for more,
- 73% if few photographs show a skyline and 88% if most do,
- 86% if the new visit was within 7 m of the old one and 76% beyond 14 m.

At 25 of the 198 stations it was wrong for more than half of the choices of six photographs.

## Checks and limits

- A [second program](audit.py) computed 7,205 decisions again from the cosines and agreed to within 0.0001 bits ([protocol](audit.txt)). The audit program that was frozen used old names of the methods and stopped. It was corrected after the test and nothing else was changed.
- The gain under a turned Sun is shown on simulation only. We know of no photographs from the Moon that show one place under two very different Suns and could serve here.
- Before the freeze we quoted 33% for the photographs of Galatea2 alone under a turned Sun, from 11 stations. On the 198 new ones it is 66%.
- Training, calibration and test ground come from the same programs, in different regions.
- At most nine of the 264 new stations lie closer than 100 m to another station of this or of the two earlier studies in the same region.
- The Apollo film was scored by several studies before.

## Files

[Plan](plan.md), [choice](choose.txt), [numbers](numbers.json), [report](report.txt), [looks after the test](after.txt), [hashes](freeze.sha256)

`bash calibrate.sh` with `pairs`, `ground`, `terrain`, `networks`, `cosines`, `choose` and `fit` repeats the training and the choice, `bash test.sh` with `ground`, `render`, `prepare`, `terrain`, `images`, `film` and `score` the test. The networks are too large for the repository.
