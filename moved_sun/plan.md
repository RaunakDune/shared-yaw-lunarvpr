# Plan: Galatea2 when the Sun has moved between two visits

Written after training and calibration on simulated ground, before the test ground was built and before any photograph from the Moon was scored with the new networks.

## Question

The [last study](../polar_light/README.md) trained image networks on close ground under a moving Sun. They found more places on photographs of polar light, but they had not been joined with the terrain matcher. The suggestion was to fit the numbers of the joint score again and to test the whole of [Galatea2](../galatea2/README.md). Does that help where the Sun has moved between the visits, as it mostly will have near the pole?

## What is known before the freeze

- **The weak spot.** On the 66 Artemis stations of the [study before](../cautious/README.md) the photographs of Galatea2 alone found 83% of the places from six documentation photographs where the Sun had turned by less than 30 degrees, and 33% of the other 11.
- **The networks of the last study do not help here.** They found 29% of these 11.
- **Fitting the numbers again does not help either.** On calibration ground, fitted on one half of the blocks and scored on the other, no new fit lowered the log loss of the whole pipeline ([table](choose.txt)). The numbers of Galatea2 have a small advantage in this comparison, since eight of them were once fitted on all these stations with the older networks.
- **The turn of the Sun as a known fact does not help.** A score that may treat places with a turned Sun in another way ([score.py](score.py)) came out nearly the same as one that may not. Cosines of wrong places do not depend on the turn.

## New networks

What had been missing are ordinary documentation photographs under a turned Sun. [turned.py](turned.py) renders the visits of Galatea2 with two Suns whose directions differ by at least 30 degrees: 3,024 pairs at new places of the development regions. Two networks learned from 40% such pairs, 25% earlier film-like pairs, 25% close ground and 10% clean pairs ([train_ms.py](train_ms.py)): `P.pt` with 322 pixels and 2,200 steps, and `Q.pt` with 224 pixels and 3,000 steps. Both start from the means of the last study.

## Choice

On the 77 calibration stations, each visited twice: with the Suns of the earlier studies, and with the Sun turned by at least 30 degrees. Four sets of networks and up to five fits were compared by the log loss of terrain and photographs together, averaged over both kinds of Suns, photographs as rendered and with a changed look, six and all photographs, documentation and panoramas, old photographs at all places and at a random half.

**Chosen: the two networks of Galatea2 and the two new ones, with the numbers of Galatea2 unchanged.** Six documentation photographs, old photographs at every place, places identified in percent:

| Networks | Numbers | Log loss | Suns as before | Sun turned |
|---|---|---:|---:|---:|
| Galatea2 | unchanged | 0.993 | 91.5 | 73.3 |
| Galatea2 and those of the last study | fitted again | 1.087 | 86.3 | 70.1 |
| Two new ones alone | unchanged | 0.991 | 90.5 | 80.6 |
| Galatea2 and two new ones | fitted again | 0.991 to 1.059 | 87.5 to 90.4 | 73.3 to 76.9 |
| **Galatea2 and two new ones** | **unchanged** | **0.972** | **91.6** | **76.8** |

The two new networks alone are better under a turned Sun and worse on photographs with a changed look (68.7 against 74.4 under the Suns as before). They are tested as well.

## Tests

1. **New ground at the six Artemis test regions**, built and rendered after this freeze ([test.sh](test.sh)): 198 stations with the Sun turned by at least 30 degrees and 66 stations with Suns drawn as in the earlier studies. Documentation photographs at all of them, panoramas at 66 and 66.
2. **Apollo film.** 46 sets of documentation photographs and 60 panoramas that several studies have scored, and the 49 sets of the study before the last. Old and new photographs come from one landing, so the Sun has hardly turned. This is a check for harm and no new evidence.

Every method sees the same photographs, maps and candidates: terrain with the sky rule, Galatea2 as it was, the chosen networks, the two new networks alone, the chosen networks with numbers fitted again, and what had been suggested, the networks of the last study with numbers fitted again.

| | Primary outcome | Supported if |
|---|---|---|
| A | Sun turned, six documentation photographs, old photographs at every place: the chosen networks identify more places than Galatea2 as it was | the 95% interval lies above 0 |
| B | The same visits: fewer bits of log loss | the interval lies below 0 |
| C | Suns as before, six documentation photographs: loses at most 5 points | the interval lies above -5 |
| D | Known Apollo film, 46 sets, six documentation photographs: loses at most 5 points | the interval lies above -5 |

Intervals are 95% from 20,000 resamples of stations within blocks, or of stations with their sets on film ([report_ms.py](report_ms.py)). A tie counts as a miss. In the test with a turned Sun the right place always has an old visit under another Sun, and wrong places have it more or less often. The chosen score does not use the turn, so it cannot profit from this.

Everything else is secondary. All results are reported, supported or not.
