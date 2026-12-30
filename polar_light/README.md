# Image networks for ground under a moving polar Sun

[Galatea2](../galatea2/README.md) recognizes a place on the Moon from a terrain map and from photographs taken there before. Its image networks were trained on simulated photographs. That helped on Apollo film and on Curiosity photographs, but on [laboratory photographs of polar light](../cautious/README.md) the trained networks did worse than SALAD as published. This study looks for the cause, trains new networks and tests them on photographs that no study here had used. The [plan](plan.md) was [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/6380e8b) before the tests, and so was the [choice of networks](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/b9f6ec3), made on simulation alone.

- **Cause.** In 81% of the earlier training pairs the direction of the Sun changed by less than 30 degrees between the two visits, so the networks could rely on shadows. At a low Sun, shadows cover much of the ground near the camera and move with the light. Two networks that differ only in whether the Sun moves in training differ by 15 to 26 points on three tests.
- **Repair.** New training pictures show close ground under Suns from every direction. The new networks found more places than those of Galatea2 on two sets of real photographs (+15 and +13 points) and on new simulated ground (+23 points).
- **Artemis stations unchanged.** On 66 simulated stations in the Artemis candidate regions the share stayed at 75%. Published SALAD finds 41% there.
- **Open.** Most of the real photographs are still not recognized: 44% are right in both new sets. On the older laboratory pictures the new networks reach 72% and published SALAD 78%. The moving Sun is not what helped there.

![Five panels. One simulated place under two Suns, change of the Sun's direction in the earlier training, recognition with the lamp unchanged and moved, results of the tests, and the effect of a moving Sun in training alone](polar_light.svg)

## Search for the cause

The laboratory pictures come from the [POLAR stereo dataset](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/): twelve sandboxes, one low lamp. They served the diagnosis and are no longer a test. The same test was built in simulation ([box.py](box.py), [simlab.py](simlab.py)), with four groups of twelve sandboxes, a lamp 8 degrees high and six pictures for each visit. The rows for the unchanged lamp and for ground without stones use two groups.

| Right sandbox of twelve | Published | Galatea2, 224 pixels | Galatea2, 322 pixels |
|---|---:|---:|---:|
| Lamp stays | 100 | 100 | 100 |
| Lamp moves, stones with sharp edges | 57 | 29 | 29 |
| Lamp moves, round stones | 58 | 31 | 33 |
| Lamp moves, no stones | 22 | 12 | 16 |

- **The change of light matters.** With an unchanged lamp every network finds every sandbox, although the camera moved by up to 0.3 m. The loss therefore comes with the change of light and not with the look of the ground.
- **The shape of the stones does not.** The earlier training showed round stones. The loss is as large with stones that have sharp edges.
- **It appears in close views.** With a field of view of 45 degrees in place of 14.5 the networks of Galatea2 lose little (42% and 51%, published 45%).
- **The earlier training lacked it.** Of 22,680 pairs, 60% have the Sun within 10 degrees of its first direction and 21% between 10 and 30 degrees. In 85% the cameras stood more than 3 m apart ([list](suns_of_training.txt)). Where the light hardly changes, shadows are good marks of a place.

Mixing the published weights with the tuned ones, as [Wortsman and others](https://doi.org/10.1109/CVPR52688.2022.00780) suggest, moves along a trade between the two kinds of ground. Tuning the aggregation of SALAD alone changes little on either.

## New networks

[box_train.py](box_train.py) renders 84 groups of up to fourteen small places, 1.2 to 5 m from the camera. Each has three visits under Suns of any direction, 70% of them below 12 degrees. Two networks were tuned with 45% of these pictures and 55% of the earlier ones ([train_pl.py](train_pl.py)). On simulation they lost 6.5 points on documentation photographs, more than the limit of 5 set before. The [choice](choice.txt) fell on using them together with the two networks of Galatea2, so that four networks vote. This doubles the time for the images.

## Results against the plan

| | Primary outcome | Result | Supported |
|---|---|---:|---|
| A | POLAR Traverse: new networks find more places than Galatea2 | +15.2 points (+8.3 to +22.7) | yes |
| B | LunaPolaris, ground alone: the same | +13.2 points (+10.1 to +16.2) | yes |
| C | New near ground, lamp moved: the same | +23.4 points (+18.0 to +29.6) | yes |
| D | Artemis stations: loses at most 5 points | -0.2 points (-1.8 to +1.3) | yes |

Share of right first choices, images alone, in percent. Intervals of 95% are in the [report](report.txt), all values in [summary.csv](summary.csv) and [paired.csv](paired.csv).

| | Published | Galatea2 | New two alone | Galatea2 and new, chosen |
|---|---:|---:|---:|---:|
| POLAR Traverse, eleven places 1 m apart, other lamp | 37.9 | 29.2 | 52.7 | 44.3 |
| LunaPolaris, ground alone, other light | 30.8 | 31.2 | 44.9 | 44.3 |
| LunaPolaris, whole picture with the walls | 53.5 | 50.3 | 66.2 | 63.6 |
| New near ground, lamp moved | 55.0 | 50.8 | 76.4 | 74.2 |
| New near ground, camera moved by 80 degrees, any light | 25.7 | 18.8 | 39.0 | 35.8 |
| Artemis stations, six documentation photographs | 41.2 | 74.9 | 71.4 | 74.7 |
| Artemis stations, six photographs of a panorama | 54.3 | 92.7 | 90.6 | 92.0 |

- **Against published SALAD** the gain of the chosen networks is clear on LunaPolaris (+13.5 points, +9.1 to +17.6) and on the new near ground (+19.2, +14.8 to +23.4). On POLAR Traverse it is not (+6.4, -3.0 to +17.0).
- **The two new networks alone** did better than the chosen four on POLAR Traverse. The rule had excluded them because of their loss on simulated documentation photographs. This was seen after the tests and does not change the choice.

[POLAR Traverse](https://doi.org/10.48550/arXiv.2403.12194) shows a bed of simulated lunar soil in a dark laboratory, [LunaPolaris](https://doi.org/10.1109/isparo66239.2025.11436512) a rover on nine drives through a test arena under three kinds of light. Neither was taken on the Moon.

## Effect of the light alone

A control network learned from close ground where both visits had the same light. It stayed 8.6 to 28.5 points behind its twin on the tests A to C. In that control the camera did not move either, so a [stricter one](light_only.md) was planned after the tests. Two more networks saw the same places from the same cameras. In one set of pictures the Sun moves between the visits, in the other it stands still. One network of 224 pixels each, right first choices in percent:

| | Sun moves in training | Sun stands still | Points gained |
|---|---:|---:|---:|
| New near ground, lamp moved | 73.0 | 46.7 | +26.3 (+19.6 to +33.2) |
| New near ground, camera moved by 80 degrees, any light | 37.0 | 35.9 | +1.0 (-1.6 to +3.7) |
| POLAR Traverse | 46.6 | 31.8 | +14.8 (+3.8 to +25.4) |
| LunaPolaris, ground alone | 39.7 | 21.5 | +18.2 (+13.2 to +23.5) |
| Older laboratory, other light | 70.1 | 68.4 | +1.7 (-4.5 to +8.0) |
| Older laboratory, other side | 52.1 | 53.4 | -1.3 (-7.3 to +4.4) |
| Artemis stations, six documentation photographs | 71.2 | 71.9 | -0.7 (-3.4 to +1.9) |

The moving Sun explains the gain on both new sets of photographs and on the new near ground. It does not explain the gain on the older laboratory pictures, where close ground under a still Sun helped as much (Galatea2 network of the same size: 55%). There the closer cameras of the new pictures may be what helped. This was not tested.

## Photographs that earlier studies had scored

| | Published | Galatea2 | New two alone | Chosen |
|---|---:|---:|---:|---:|
| Laboratory sandboxes, other light | 78% | 58% | 75% | 72% |
| Laboratory sandboxes, other side | 50% | 38% | 55% | 49% |
| Curiosity, earlier panorama found | 25 of 41 | 35 | 35 | 34 |
| Apollo, sets of documentation photographs | 15 of 44 | 19 | 19 | 21 |
| Apollo, panoramas | 20 of 43 | 26 | 26 | 26 |

Images alone. Published SALAD keeps a lead of 6.2 points in the laboratory with other light (-0.3 to +12.8). The new networks close most of the gap and not all of it ([intervals](after.txt)).

## Related work

- [Georgakis and Ansar](https://seal.ae.gatech.edu/sites/default/files/2024-09/GeorgakisGeorgios.pdf) saw the same weakness in views of the lunar south pole from above. Matchers as published fail when the direction of the Sun changes by more than 60 to 90 degrees. Training on renderings with the Sun all around repaired theirs. [Pisanti and others](https://doi.org/10.48550/arXiv.2502.09795) did the same for maps of Mars.
- [Kumar and others](https://doi.org/10.48550/arXiv.2202.10054) show that tuning a whole network can spoil good features for data unlike the training data.
- [Encinar Gonzalez and others](https://doi.org/10.48550/arXiv.2511.05404) tuned DINOv2 on ground that resembles a planet and gained, while training SALAD anew did harm.
- [Casadesus Vila and Gao](https://doi.org/10.48550/arXiv.2610.30774) compared feature matchers on POLAR Traverse and LunaPolaris. We know of no earlier test of place recognition on these two sets.

## Checks and limits

- A [second program](audit_pl.py) computed 7,280 decisions again from the saved descriptors and found no difference ([protocol](audit.txt)).
- POLAR Traverse has eleven places along one line and LunaPolaris one route of 30 m. The intervals treat places or pieces of the route as independent.
- One visit of LunaPolaris has no right old picture and was left out for all networks.
- Four networks were compared with two. The new two alone, the same number as in Galatea2, also gained in the tests A to C.
- Training varies. `n2.pt` and `n6.pt` follow the same recipe with other random numbers, and `n2.pt` started with fewer groups. They reached 77% and 70% on the older laboratory pictures.
- The new networks were not joined with the terrain matcher here. The numbers of the [score](../cautious/README.md) that joins them were fitted for the old networks. [The next study](../moved_sun/README.md) fitted them again and tested the whole pipeline. These networks did not help it.
- All simulated ground of the near tests comes from one renderer, which also made the training pictures.

## Files

[Plan](plan.md), [stricter control](light_only.md), [choice](choice.txt), [report](report.txt), [second look](second_look.txt), [intervals after the choice](after.txt), hashes of [programs](freeze.sha256), [pictures](inputs.sha256) and [networks](networks.sha256)

The numbers of the diagnosis are in `data/`. `python box_train.py train 1 84` and `python ground_pl.py new 31 0 15` render the ground. `trav_get.py` and `luna_get.py` fetch single pictures out of the published archives. `test_pl.py`, `fresh_pl.py` and `report_pl.py` run the tests. The photographs of both datasets are not in the repository. LunaPolaris is © 2025 University of Luxembourg, database by Dave van der Meer, SnT SpaceR, CC BY 4.0. POLAR Traverse and the POLAR stereo dataset state no license. The networks are too large for the repository.
