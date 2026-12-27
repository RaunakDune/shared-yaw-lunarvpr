# Polar light, and Sun headings that correct themselves

Written before any test region of this study was rendered and before any Chang'e 3 panorama was scored.

## Questions

1. The Sun network of the [last study](../sun_heading/README.md) bends its headings on Apollo film. Can the matcher find the bend from the rotations between the views of one panorama and allow for it?
2. At the candidate regions for Artemis the Sun stands between 0 and 8 degrees high. Parts of the skyline are dark, shadows cover the foreground and the Sun shines into the lens. Does a matcher that knows where the Sun stands identify more places there than one that expects to see the whole skyline?
3. Do the methods work on photographs from other cameras? Chang'e 3 returned complete panoramas from its rover and its lander.

## Simulated polar ground

The ground is the 5 m shape-from-shading model of [Bertone et al.](https://doi.org/10.5281/zenodo.17954508), made from orbital images of the 13 regions that NASA named in 2022. The map used for matching is the LOLA model that this model started from, with added error. The two differ by 0.7 to 1.2 m (standard deviation). Distant ground out to 190 km comes from the 20 m and 240 m [LOLA models](https://pgda.gsfc.nasa.gov/products/90).

Six of the 13 regions are also among the nine that NASA kept in 2024. They are the test: Nobile Rim 1 and 2, Haworth, de Gerlache Rim 2, Malapert Massif and Leibnitz Beta Plateau (now Mons Mouton Plateau). Six regions that were dropped serve for development: Amundsen Rim, Connecting Ridge and its extension, Faustini Rim A, Peak Near Shackleton and de Gerlache-Kocher Massif. De Gerlache Rim is left out because it overlaps a test region. The other three regions of 2024 have no such model.

[polar.py](polar.py) renders the ground with the Sun of a random hour of the lunar year, cast shadows out to 190 km, a finite solar disk, light scattered into shadows, glare only where the Sun reaches the lens, and exposure by the light in each photograph or in the sweep. Two thirds of the stations are drawn in sunlight and one third in shadow while the Sun is up. Eleven stations at least 600 m apart form a block, and the other ten are the wrong candidates. The listed coordinate is off by up to 50 m.

| Blocks | Regions | Use |
|---|---|---|
| 521 to 527 | Amundsen Rim, Connecting Ridge, its extension | single photographs for the network (4,032) |
| 531, 532 | Faustini Rim A, de Gerlache-Kocher | check of the network |
| 501 to 504 | Amundsen Rim, Connecting Ridge, its extension | choice of settings, 44 panoramas |
| 511 to 514 | Faustini Rim A, Peak Near Shackleton, de Gerlache-Kocher | output scale, 44 panoramas |
| 601 to 606, 611 to 616 | the six test regions, twice | test, 132 panoramas |

## Method

**Lit edge.** For the Sun of the known hour, [light.py](light.py) computes how likely each piece of the map is to be in sunlight, from the horizon toward the Sun and the local slope. For every position and azimuth it follows the visible ground downward from the true skyline and derives the expected height of the highest lit ground and its variance. Every view is compared with the true skyline and with this lit edge and keeps the better match ([match.py](match.py)). The rest of the matcher is that of the [flat site study](../flat_sites/README.md).

**Sun network.** The two networks of the last study are trained again on the 4,608 mare photographs and 4,032 polar photographs ([net.py](net.py)).

**Unknown bend.** A photograph with the Sun at angle r from the camera axis is expected to answer r - B sin(r). B is one number per panorama, between 0 and 30 degrees in steps of 3, with a prior weight of one half on zero and the rest shared equally. The score of a place is averaged over B, headings and positions. No map, station or measured heading enters the choice of B in advance.

When the Sun stands higher than 10 degrees, all ground is taken as lit and only the true skyline is used, with the settings of the flat site study.

## Settings

All settings were chosen on blocks 501 to 504 and on mare regions 1 to 6. [scan.csv](scan.csv) lists every run. The settings of the flat site study stay except for one: skyline columns may depart by up to 8 degrees from a straight line, against 1.5 degrees on flat sites, because polar skylines are steep. The settings of the lit edge are in [run.py](run.py), and [config.json](config.json) holds what changed after the first runs. Two ideas were dropped. Counting dark azimuths as evidence raised the log loss, so it has weight zero. Matching the lit edge alone, without the true skyline as an alternative, identified only 28 of 44 places from six views, against 35 at the same settings.

## State at the freeze

Correct among 44 with sparse links, and log loss in bits after the output multiplier. The multipliers were fitted on the calibration blocks ([fit.py](fit.py)), so the calibration losses are slightly favorable.

| Method | Develop, all views | Develop, six | Calibrate, all views | Calibrate, six |
|---|---:|---:|---:|---:|
| True skyline, no Sun | 35, 1.10 | 30, 1.26 | 34, 0.94 | 31, 1.59 |
| True skyline, Sun heading of the last study | 33, 1.16 | 31, 1.20 | 36, 0.89 | 32, 1.36 |
| Lit edge, no Sun heading | 39, 0.50 | 37, 0.75 | 42, 0.27 | 40, 0.30 |
| **Lit edge, new Sun heading, unknown bend** | 40, 0.32 | 39, 0.52 | 42, 0.14 | 41, 0.30 |
| Lit edge, true headings | 42, 0.23 | 39, 0.44 | 43, 0.10 | 42, 0.23 |

The soft solver identifies 32 of 44 calibration places from six views with links as found, at 1.26 bits.

At the pole the network of the last study misses the heading by a median of 15 degrees. The new networks miss it by 2.5 degrees, and by about 1.5 degrees on mare as before.

Bent headings on mare regions 11 to 14, sparse links: with all views the Sun heading of the last study identifies 41 of 44 (0.46 bits) and the new one 40 (0.34). With six views they identify 42 (0.41) and 41 (0.34). On regions 1 to 6, which also trained the network, they identify 62 and 64 of 66 with all views.

## Tests

**Artemis regions, 132 panoramas.** Links are those of the image matches, or sparse as in the last study. All candidates, maps, skylines and links are shared by the methods.

1. Primary: six views and sparse links, the new matcher with Sun headings against the true skyline with the Sun heading of the last study as frozen there.
2. Primary: six views and links as found, the new matcher against the [soft solver](../camera_offset/README.md) as frozen there.

**Bent headings on mare, 66 panoramas.** Six new mare regions drawn by [choose.py](choose.py), at least 100 km from every earlier one. The network's answers are bent on purpose by 0 to 25 degrees, with a second harmonic and noise that the model does not know.

3. Primary: all views and sparse links, the new Sun heading with unknown bend against the Sun heading of the last study.

We report unique top choices, log loss and Brier score, with 95% intervals from 20,000 resamples of stations within regions and of whole regions. A comparison is supported if the interval for accuracy or log loss excludes zero in favor of the first method and the other point estimate is no worse. Stations in sunlight and in shadow are reported separately. Controls: the lit edge without a Sun heading, true headings, no bend, and undistorted headings.

**Chang'e 3.** Five panoramas from the rover Yutu at four places and three from the lander, at one landing site. The labels give the direction of every frame and of the Sun, so the heading error of each photograph is known. The site is compared with ten random places within 5 km and with 200 within 8 km, all on slopes of at most 15 degrees. All eight panoramas come from one site, so this is a check of the method on other cameras and no estimate of its accuracy. The panoramas were looked at and their skylines extracted before this freeze. No score, heading or Sun output had been computed.

**Apollo replay.** The panoramas of the last study follow with the new network and the unknown bend. They have been scored before and led to the bend, so they do not count as a test.

Chandrayaan-3 images are behind a registration and were not available at the freeze. If they become available, they will be processed with these frozen settings.
