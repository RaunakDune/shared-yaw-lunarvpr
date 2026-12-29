# A more cautious image score for Galatea2

Written after development and calibration on simulated ground, before the fresh ground was built and before any fresh photograph was scored.

## Question

On Apollo film the images of [Galatea2](../galatea2/README.md) helped with one and with three photographs of a visit and harmed with all of them. Its images alone lost 3.30 bits with six photographs, against 3.49 for an even guess. The score counted many agreeing photographs almost as if each were a new witness. Can a score fitted on simulation alone be made more careful, and does it then lose less on photographs that are unlike those of the training?

The change follows from that result on film. No number below was chosen by a score on film.

## Change

Only the image score changes ([cautious.py](cautious.py)). Networks, sky rule, terrain matcher, terrain factors and the factors of the sum are those of Galatea2.

**Two questions instead of one.** Galatea2 gave every place with old photographs a log ratio against a place without any. That one number had to say which of the photographed places it is and whether it is one of them at all. The networks can answer the first question and hardly the second. With documentation photographs of development ground the old score lost 1.5 to 2.3 bits on the second, where a coin loses 1. The two are now answered apart.

- **Which one.** The evidence of n photographs is divided by 1 + k (n - 1), which follows if each photograph has an error of its own and all share one more. It cannot exceed that of 1/k independent photographs. A photograph that looks a little like every place tells nothing, so a share l of its mean cosine over all places is subtracted. Each photograph has a chance q of saying nothing.
- **Whether.** The log odds that it is one of them grow with how far the photographs set one place apart from the others, u + v s.

**A range of quality for the fit.** Nobody knows how well the networks work on real photographs. The numbers are fitted on a range from photographs as rendered to photographs in which almost nothing can be recognized ([shift.py](shift.py)). Every visit gets a look of its own in tone, detail and frame. Five levels have the same weight: as rendered, one change, mix, hard, wreck. All ranges are round numbers.

Laws were compared on the 77 development stations ([figures](choose.txt)). Log loss in bits, mean over numbers of photographs, documentation photographs:

| Which one | As rendered | Mix | Hard | Wreck |
|---|---:|---:|---:|---:|
| Galatea2 | 1.27 | 2.45 | 4.15 | 6.20 |
| new law | 1.27 | 2.28 | 3.16 | 3.79 |
| even guess | 3.46 | 3.46 | 3.46 | 3.46 |

The bound and a power law gave nearly the same loss (2.43 and 2.45 bits over the range). A fit on the first half of the range alone was better as rendered (1.18) and worse at hard and wreck (3.39, 4.71). The new law with all its terms had the lowest loss and was fitted on the 77 calibration stations ([figures](calibrate.txt), [settings](cautious.json)).

State on calibration ground, six documentation photographs as rendered, correct first choices of 77 and log loss in bits ([more](state.txt)):

| Old photographs | Terrain, sky rule | Galatea2 | Galatea2, new score |
|---|---:|---:|---:|
| At every place | 38.4, 2.20 | 69.8, 0.46 | 70.1, 0.48 |
| At a random half | 38.4, 2.20 | 47.1, 1.77 | 54.2, 1.46 |
| Everywhere but at the right place | 38.4, 2.20 | 69.5, 0.41 | 31.7, 2.40 |

The last row is a cost that I expect in the tests too. The old score leaned toward *elsewhere*, and there this is always right.

## Tests

**1. Fresh ground at the Artemis candidate regions.** Blocks 951 to 956: 66 new stations in the six test regions of the earlier studies, built and rendered after this freeze with the frozen programs of Galatea2 ([polar.sh](polar.sh)). Documentation photographs and panoramas, as rendered and with the level mix.

**2. Apollo photographs that no study here has used.** [fresh_sets.py](fresh/fresh_sets.py) lists what the Apollo Lunar Surface Journal has left. Photographs of the 500 mm lens, from inside the module or from orbit and blank frames are out. Repeats are dropped by the rule of [../new_film](../new_film/README.md). Left are 322 photographs in 49 sets:

- **At a listed station**, 11 sets with 117 photographs from Apollo 12, 15 and 17. Many are close views of one boulder.
- **On the way**, 38 sets with 205 photographs from Apollo 16 and 17, taken from the moving rover between two stops. Only the middle half of every way is used. Nobody had taken a panorama there, so no station is right. In 32 sets the straight line of the way stays at least 150 m from every station with old photographs.

The answer to be found is one of the stations with old photographs or *elsewhere*. Half of the prior is for elsewhere and half is shared by the stations. A score that says nothing loses 1 bit where elsewhere is right, and 1 bit more than the log of the number of stations at a station. Where a fresh set comes from a station without old photographs, elsewhere is right.

**3. Laboratory photographs of polar light.** Nobody has published photographs from the ground of the south polar regions that could serve. The [POLAR stereo dataset](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/) of NASA Ames shows twelve sandboxes with rocks and craters under one low lamp in a dark room. Every sandbox is a place. An old and a new visit differ in the direction of the lamp (*light*) or also in the side from which the camera looks (*side*, 90 degrees apart). Each has six pictures, three squares of both cameras ([lab.py](lab.py)). Only the images can decide, and the pictures of a visit overlap.

**4. Known film**, 46 sets and 60 panoramas, as a repeat.

The methods are terrain with the sky rule, Galatea2 with its old image score and Galatea2 with the new one, on the same photographs, maps and candidates.

| | Primary | Supported if |
|---|---|---|
| A | Fresh Artemis ground as rendered, six documentation photographs, old photographs at every place: Galatea2 with the new score loses at most 5 points of accuracy | lower end of the interval above -5 |
| B | The same with old photographs at a random half of the places: the new score identifies more places than the old one | interval above 0 |
| C | Fresh Apollo film, all photographs of a set, images alone, one of the stations or elsewhere: fewer bits than the old score. Sets at stations with old photographs count half, all others half. Ways of at least 150 m | interval below 0 |
| D | Laboratory, other side, six photographs, images alone, which of the twelve: fewer bits than the old score | interval below 0 |

Everything else is secondary and is reported in full: one, three and all photographs, old photographs everywhere but at the right place, level mix, hits at the 11 fresh station sets. Intervals are 95% from 20,000 resamples of stations within blocks, of stops and ways, or of sandboxes ([report.py](report.py)). A tie counts as a miss.

**Seen before the freeze.** The fresh photographs were downloaded, cut and searched for skylines, and the frozen terrain matcher and Sun network were run on them. No result of these steps was looked at except the number of sets. The laboratory pictures were looked at to place the squares. The law was changed twice on development and calibration ground before this plan: a first version lowered only the growth with n, a second fitted both questions with one number.
