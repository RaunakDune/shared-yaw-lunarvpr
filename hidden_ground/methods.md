# Methods

## Ground and maps

[ground.py](ground.py) starts from the 2 m mare regions of the [flat site study](../flat_sites/methods.md) or from the 5 m polar regions of the [last study](../south_pole/methods.md). Rolling ground adds Gaussian relief with a Hurst exponent of 0.8 below a wavelength of 1 km. The map of mare and rolling ground is the truth smoothed with a Gaussian of 3 to 25 m, plus noise of 0.08 to 1 m that is correlated over 3 to 15 m. Both ranges are sampled on a logarithmic scale, one value per block. The polar map is the LOLA model of the last study with noise of 0.3 m at 15 m and at 300 m.

Around each station, cells of 0.5 m hold craters down to 1.5 m, rocks of 0.5 to 3 m and fine relief that the map never contains. In the earlier studies no small crater came within 30 m of the camera. Here they may lie under it. Rocks keep 3 m away.

Stations are at least 600 m apart on slopes up to 15 degrees. For every second one, up to 400 random places are tried until one is found where the ground within 60 m forms at least half of the skyline seen from 0.9 m. If there is none, the place with the largest share is used.

## Photographs

[rover.py](rover.py) uses the light, film and lens of the [polar renderer](../south_pole/polar.py) on all ground. On mare and rolling ground the Sun is 4 to 45 degrees high, half of the time below 15. At the pole it is that of a random hour. The camera is 0.7 to 1.2 m above the ground, and the matcher is told this height.

A drive is a smooth random path. The photographs lie at random points of it. The camera looks along the path with a standard deviation of 30 degrees, and in 15% of cases backward. It is tilted down by 11 degrees, and rover and slope add 4 degrees in pitch and roll. The listed coordinate is up to 30 m from the middle of the path. The matcher takes every photograph as a separate view with unknown position within 60 m, heading and tilt. It is told only the nominal 11 degrees.

A low panorama has 8 to 24 photographs from one place with overlap, and links between them come from image matches as before.

## Missing relief

Let a(r) be the angle of the ground of the map at range r along one azimuth, seen from the camera. The true ground differs from the map by e(r) at range r and by e(0) at the camera. We take e as a stationary process with standard deviation 0.28 k meters and a correlation that falls as exp(-r / 12 m). The camera stands z standard deviations low, which means e(0) = -0.28 k z. Given that, the ground at range r is raised on average by

    0.28 k z (1 - c),   c = exp(-r / 12 m)

and scatters around this by 0.28 k sqrt(1 - c²). Divided by r, both become angles. The chance that all ground nearer than 0.8 of the range of the map's skyline stays below an angle y is approximated by a product of normal distribution functions over independent stretches of 12 m. [rise.py](rise.py) evaluates this at 50 ranges from 3 to 1,500 m and replaces it by a Gumbel law with the same values at two heights near the quantiles 0.2 and 0.8.

The observed skyline is the larger of two heights. One is the skyline of the map, moved by the same z and with a standard deviation of 0.04 degrees plus 0.28 k meters divided by its range. The other is the Gumbel height. The density of the larger one has a closed form and is used column by column in the second pass. The first pass needs normal laws, so there the mean and variance of the larger height are used after [Clark (1961)](https://doi.org/10.1287/opre.9.2.145).

On 198 development skylines computed from the true ground, without photographs, the mean log density per half degree of azimuth rose from -1.34 with the older error model to -0.33 with the best k per station and 0.02 with the best k and z.

## Search

[hide.py](hide.py) follows the two passes of the last study for each of the 20 combinations of k and z.

1. Costs of all headings in whole degrees at every fourth position, for all combinations. Each place keeps its four best combinations.
2. The same at all 177 positions within 60 m, for those four. The best 24 positions and 6 headings go on.
3. Column by column fit of the tilts with false columns, the larger of the two heights and heading errors in steps of half a degree.

The cost of a view is bounded at 7 log units above its best explanation at any place. The bound is common to all combinations, so that their evidence can be compared. A combination that was not kept keeps the distance to the best kept one that the first step gave it.

For a drive this is done for every photograph. The scores are summed over photographs for each k and bend, after averaging over z, positions and headings, and then averaged over k and bend.

Compared with the last study, the second pass uses whole degrees that count twice, and the fit of each view starts from the first pass. The control "without missing relief" runs this program with k = 1, z = 0 and no Gumbel height. It therefore contains every change except the missing relief and the average over k. [real_plain.py](real_plain.py) runs the same control on the real photographs. It was written after the test.

## Sun heading

Network, temperature and weights are those of the last study. The bend B runs from 0 to 57 degrees in steps of 3, since beyond 57.3 degrees r - B sin(r) no longer grows with r. In the bent test B is drawn from 0 to 50 degrees with the same second harmonic and noise as before.

## Soft solver

[soft.py](soft.py) runs the soft solver as frozen in the [camera offset study](../camera_offset/README.md) on six views with links as found. Its skylines are computed at the listed coordinates from the true camera height.

## Surveyor

The panoramas are [Surveyor 3](https://www.planetary.org/articles/0856) and [Surveyor 7](https://planetary.org/space-images/surveyor-7-panorama) as assembled by Philip Stooke (NASA, Philip Stooke). [surveyor_sky.py](surveyor_sky.py) takes the first bright pixel below the black sky in every column. Columns where the lander covers the skyline were listed by eye. Skylines remain for 300 and 330 of 360 degrees. The panoramas do not say where the horizontal is, so a constant from -4 to 9 degrees is searched like the position.

[surveyor_ground.py](surveyor_ground.py) puts the 2 m NAC terrain models ([Apollo 12](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_APOLLO12), [Surveyor 7](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_SURVEYOR7)) on a grid of 5 m around the landers and SLDEM2015 elsewhere. The heights of the two models differ by a standard deviation of 2.3 m at Surveyor 3 and 3.2 m at Surveyor 7, and moving one of them by 60 m raises this. The camera height of 1.6 m is approximate.

[surveyor_check.py](surveyor_check.py), [surveyor_near.py](surveyor_near.py) and [surveyor_loose.py](surveyor_loose.py) were written after the scores were known. The first two fit heading, tilt and a constant to the drawn skyline at places around the lander. The third repeats the scoring with an error of 0.3 degrees for the skyline in the photographs.

## Statistics

A decision counts if the true place has the single highest score. Output multipliers were fitted on the calibration blocks ([fit.py](fit.py)). Standing panoramas use the multiplier of the last study for its matcher and that of the low panoramas for the new one. Intervals come from 20,000 resamples of stations within blocks. A second set resamples whole blocks, of which there are twelve (six for standing panoramas).
