# Relief missing from the map

Written before any test ground of this study was rendered and before any Surveyor panorama was scored.

## Questions

On 19 photographs from the Chandrayaan-3 rover the [last study](../south_pole/README.md) could not find the landing site. The camera stood 0.9 m above the ground, and in at least five photographs the horizon was formed by ground less than 40 m away that the terrain model does not contain. Missing relief can only add ground in front of the skyline of the map. It never removes the skyline.

1. Does a matcher that knows this identify more places from a low camera whose map misses nearby relief?
2. Does it lose anything on the panoramas from standing height for which the older matcher was made?
3. Can the unknown bend of the Sun headings be allowed to grow beyond 30 degrees at little cost?

## Simulated ground

[ground.py](ground.py) builds three kinds of ground, each 16 km wide.

- **Mare**, with the craters of the [flat site study](../flat_sites/README.md).
- **Rolling**, the same with added relief of 0.5 to 3 degrees RMS slope over 100 m.
- **Polar**, the shape-from-shading ground of the last study.

For the first two kinds the map is the truth blurred with a standard deviation of 3 to 25 m, plus noise of 0.08 to 1 m. These ranges are wider than in the earlier studies. For polar ground the map is the older LOLA model with added error. Craters up to 6 m (15 m at the pole) and rocks up to 3 m stand only in the truth. Every range is a round number chosen before development, and none was adjusted to a real photograph.

Each block has 11 stations at least 600 m apart, and the other ten are the wrong candidates. Every second station is drawn from hollows, where ground within 60 m forms at least half of the skyline seen from 0.9 m. The two groups are reported separately.

[rover.py](rover.py) renders the following.

- **Drives.** 6 to 20 single photographs along a path of 20 to 60 m from 0.7 to 1.2 m above the ground. Every photograph has its own place, heading and tilt. The matcher knows none of them.
- **Low panoramas.** 8 to 24 overlapping photographs from one place at the same heights.
- **Standing panoramas.** The scenes of the last study from 1.35 to 1.7 m at the Artemis regions.

| Blocks | Ground | Use |
|---|---|---|
| 701 to 733 | mare and rolling at regions 1 to 6 of the flat site study, polar regions 0, 5 and 6 | choice of settings, 198 drives and 198 low panoramas |
| 741 to 753 | regions 11 to 14, polar regions 3, 8 and 12 | output scale, 77 of each |
| 801 to 806 | six new places drawn by [choose.py](choose.py), at least 100 km from every earlier one, three mare and three rolling | test, 66 of each |
| 811 to 816 | the six Artemis test regions with new stations | test, 66 of each and 66 standing panoramas |

## Method

**Missing relief** ([rise.py](rise.py)). The height of the ground relative to the camera is that of the map plus an error whose standard deviation grows with distance to k times 0.4 m and which repeats over about 12 m. For a given k the highest ground nearer than the skyline of the map follows a Gumbel law whose location and scale are computed along every line of sight. The observed skyline is the larger of that height and the skyline of the map. The camera may also stand z standard deviations below the ground of the map, which raises all nearby ground together. The score of a place is averaged over k (0.5, 1, 2, 4), over z (-1 to 3 with a normal prior), over positions, headings and bends ([hide.py](hide.py)). All photographs of a drive share k and the bend. Each has its own z.

**Light.** The lit edge of the last study is now an alternative to the true skyline at every height of the Sun. Before, it was used only below 10 degrees.

**Bend.** The Sun heading may be bent by 0 to 57 degrees. Half of the prior weight lies on zero and the rest falls by a factor e every 15 degrees.

**Drives.** Scores of a drive are divided by the square root of the number of photographs before the output multiplier, for every method.

The Sun network is that of the last study without further training.

## Settings

All settings were chosen on blocks 701 to 733. [scan.csv](scan.csv) lists every run. Runs before driveC searched headings in steps of one degree in the second pass and half a degree since then. The weight of correlated columns fell from 0.15 to 0.1. These ideas did not help and were dropped: a larger k of 8, a lower weight for the Gumbel law, a smaller scale of the missing relief after the tilt is fitted, an error of the edge that grows with k, and missing relief in front of the lit edge.

## State at the freeze

Correct choices, and log loss in bits after the output multiplier. The multipliers were fitted on the calibration blocks ([fit.py](fit.py)), so the calibration losses are slightly favorable. The development columns use blocks 701 to 713 and their own best multiplier. Panoramas have six views and sparse links.

| Method | Drives, develop (99) | Drives, calibrate (77) | Low panoramas, develop (99) | Low panoramas, calibrate (77) |
|---|---:|---:|---:|---:|
| Matcher of the last study | 64, 1.69 | 48, 1.63 | 61, 1.75 | 50, 1.63 |
| New without missing relief | | 49, 1.63 | | 50, 1.62 |
| New, bend up to 30 degrees | 75, 1.20 | 53, 1.41 | 67, 1.62 | 49, 1.63 |
| **New, bend up to 57 degrees** | 75, 1.28 | 53, 1.43 | 66, 1.63 | 49, 1.65 |
| New, true headings | | 59, 1.19 | 67, 1.38 | 54, 1.44 |

The soft solver identifies 36 of 77 calibration panoramas from six views with links as found, at 2.57 bits. The gain on drives appears on both sets. The gain on panoramas does not appear on the calibration blocks, so we do not expect a clear result in the second test below.

With headings bent by up to 50 degrees the development drives give 72 (1.39) with bends up to 30 degrees and 71 (1.36) with bends up to 57.

## Tests

All methods share candidates, maps, skylines and Sun outputs.

1. Primary: drives, the new matcher against the matcher of the last study as frozen there.
2. Primary: low panoramas, six views and sparse links, the same comparison.
3. Primary: low panoramas, six views and links as found, the new matcher against the [soft solver](../camera_offset/README.md) as frozen there.
4. No loss: standing panoramas, six views and sparse links, the new matcher against that of the last study.

We report unique top choices, log loss and Brier score, with 95% intervals from 20,000 resamples of stations within blocks and of whole blocks. A comparison is supported if the interval for accuracy or log loss excludes zero in favor of the first method and the other point estimate is no worse. The fourth asks whether the accuracy interval stays above -5 points and the log loss is no worse. Controls: the new matcher without missing relief and with all other changes, without a Sun heading, with bends up to 30 degrees, and with true headings. Drives are also scored after their Sun headings are bent on purpose by up to 50 degrees.

**Surveyor 3 and 7.** One panorama each, assembled by Philip Stooke from pictures of the lander's camera, 1.6 m above the ground. The skylines were extracted and looked at before this freeze ([surveyor_sky.py](surveyor_sky.py)), and the terrain models were built. No score had been computed. The time of the pictures is unknown, so no Sun heading is used and the comparison is between the two matchers without it. The width of a panorama is taken as 360 degrees, which the source does not state. Surveyor 3 stands inside a crater about 200 m wide. With one decision each these are examples.

**Photographs scored before.** Chang'e 3, the 19 photographs of Chandrayaan-3 and the 89 Apollo panoramas follow with frozen settings ([real.py](real.py)). Chandrayaan-3 led to this study, so its result is a check of the diagnosis and no test.
