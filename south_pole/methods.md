# Methods

## Polar ground

[terrain.py](terrain.py) cuts a square of 16 km from the 5 m model of each region ([Bertone et al.](https://doi.org/10.5281/zenodo.17954508), CC BY 4.0). Shape from shading adds detail from orbital images to a LOLA model, and the archive also holds the difference between the two. The shaded model is the ground of the simulation. The LOLA model is the map. We add noise with a standard deviation of 0.3 m at 15 m and at 300 m to the map, 1 m to the 20 m model and 4 m to the 240 m model. In places that are never lit the shaded model has no detail of its own, so there the map error is only the added noise.

[polar.py](polar.py) puts craters up to 15 m and rocks into cells of 0.5 m around the camera and finer relief into cells of 8 cm and 1 cm, as in the [flat site study](../flat_sites/methods.md). Camera, film size and motion are those of the [last study](../sun_heading/methods.md).

## Polar light

The hour is drawn from the lunar day and the season from the lunar year, with a solar declination of up to 1.54 degrees. Hours with the Sun below 0.2 degrees are drawn again. Two thirds of the stations are placed at an hour when more than half of the solar disk is visible from the camera, and one third at an hour when it is not. When a station has no such hour in 3,000 draws, the first hour stands.

For every cell of seven nested grids, from 1 cm to 480 m, the program finds the horizon toward the Sun out to 190 km with the curvature of the Moon, and from it the visible share of the disk. Brightness follows the Lommel-Seeliger law with a phase function. Ground in shadow receives 0.05 to 1% of the light of a sunlit slope. Stray light, ghosts and the disk itself appear only as far as the Sun reaches the lens. In 60% of sweeps every photograph is exposed by its own content within one to five stops, in the others one exposure serves the sweep. Response, contrast, grain and blur vary per sweep. The Moon's own earthshine and permanently shadowed ground without any lit relief in view are not modeled separately.

## Expected lit edge

[light.py](light.py) works on the map alone. For the known hour it gives every cell the chance

    N((e - h) / 0.4) N((i - 1) / 4)

with e the elevation of the Sun, h the horizon toward the Sun and i the elevation of the Sun above the slope of the cell over 20 m, all in degrees. N is the normal distribution function. Along one azimuth the visible ground climbs from the feet of the camera to the true skyline. Going down from the skyline, bright ground is met at a rate of this chance per 0.15 degrees. That gives the distribution of the highest bright point, of which the program keeps the mean height and the variance. The variance includes the map error, 0.4 m divided by the range of each point.

[match.py](match.py) compares every view with the true skyline and with this edge and keeps the better one, since an exposure made for shadow shows the whole skyline and one made for sunlit ground does not. Columns up to 8 degrees from a straight line through the skyline are used, against 1.5 degrees on flat sites. We also tried to count azimuths without any edge as evidence for dark ground there. On the development blocks this raised the log loss and it is not used.

## Sun network

[net.py](net.py) trains the two networks of the last study again, on its 4,608 mare photographs and 4,032 polar ones. New in training are random black borders, because panoramas of other cameras do not fill the frame. The hashes of the networks are in [networks.sha256](networks.sha256).

## Unknown bend

Let r be the angle of the Sun from the camera axis. The network is expected to answer r - B sin(r), with the same B for all views of a panorama. The probability of its answer is evaluated for B = 0, 3, ..., 30 degrees and every heading of each group of linked views. B = 0 has half of the prior weight. The score of a place sums over B, over the headings of every group and over positions. Views that are linked must agree in heading, which is what tells one B from another. The temperature, the share of useless photographs and the weight of repeated evidence are those of the last study.

[mare.py](mare.py) bends the answers of the network on purpose: B is drawn from 0 to 25 degrees, a second harmonic with a standard deviation of 2 degrees is added, and every photograph is turned by a random 3 degrees.

## Chang'e 3

[ce3_views.py](ce3_views.py) turns the frames of the panoramic camera (19.7 degrees wide) and the lander's terrain camera (22.9 degrees) into sixteen wide photographs per panorama. The PDS labels give the direction of every corner of a frame in the local east, north and up frame. We checked this frame twice. The shadow of the camera points opposite the Sun of the label within a degree in both panoramas that show it, and the lander appears where the rover's position puts it. In the labels of the terrain camera the angle of the mast has the wrong sign. This shows at the seams between the rows of a panorama and we reverse it.

A column has a skyline only if sky was photographed right above the edge. The rover panoramas end near the horizon, and only 18 to 27% of their columns pass, against 51 to 57% for the lander.

[ce3.py](ce3.py) places the 5 m [NAC terrain model](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_CHANGE3) around the lander at [44.1214 N, 340.4884 E](https://www.lroc.asu.edu/images/751) and fills the rest from LDEM 128. The listed coordinate is the lander, and the rover stood 20 to 41 m from it. The camera height is 1.5 m for the rover and 2.6 m for the lander, from the heights in the labels. Wrong places are drawn at random within the NAC model.

## Chandrayaan-3

[ch3.py](ch3.py) and [ch3_ground.py](ch3_ground.py) are described in their [plan](plan_chandrayaan3.md). The heights of the NAC model and of LOLA differ by a standard deviation of 4.3 m. Moving LOLA by one cell of 240 m in any direction raises this to 17 m or more, so the two maps are aligned. The azimuth of the lander in the five photographs that show it follows from the Sun's azimuth, the answer of the new network and the column of the lander in the image.

## Stress tests

[robust.py](robust.py) repeats the test on blocks 611 to 616 with one change each. For the wrong clock the Moon is turned by 6.1 degrees before the lit edge is computed. For the worse map, noise with a standard deviation of 1 m at 15 m and again at 300 m is added to the 5 m map, and the matcher is not told. The figure views come from [example.py](example.py).

## Statistics

As in the last study. A decision counts if the true place has the single highest score. The output multiplier of each method was fitted on the calibration blocks with sparse links ([fit.py](fit.py)). Intervals come from 20,000 resamples of stations within regions. A second set resamples whole regions, of which the polar test has six.
