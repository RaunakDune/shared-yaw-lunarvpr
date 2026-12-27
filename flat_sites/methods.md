# Methods

## Simulated ground

[mare.py](mare.py) builds a region 16.4 km wide with 2 m cells. The base is the relief of a real mare from [LDEM 128](https://pds-geosciences.wustl.edu/missions/lro/lola.htm). Craters from 6 to 500 m are stamped into it by [stamp.c](stamp.c). Small lunar craters reach an equilibrium in which new craters erase old ones, with a cumulative density close to a D^-2 law ([Minton et al. 2019](https://arxiv.org/abs/1902.07746)). We draw a density of 0.02 to 0.06 D^-2 per square meter up to a diameter of 60 to 240 m and a D^-3 law above it. The ratio of depth to diameter runs from 0.01 to 0.14, with most craters shallow. Fractal relief with a slope of 0.3 to 0.9 degrees over 100 m is added below a wavelength of 1.5 km.

The map used for matching is a blurred copy (3 to 6 m) with two errors. One has a standard deviation of 0.08 to 0.32 m and a correlation length of 3 to 8 m. The other grows with distance. Two NAC terrain models of the same Apollo 15 ground differ by about 0.3 m at scales below 20 m and 0.5 to 0.6 m below 200 m ([output](map_error.txt)). [slopes.txt](slopes.txt) lists the slopes of four draws of this terrain and of eight real mare terrain models at the same baselines.

[scene.py](scene.py) renders the ground around each camera with cells of 1 cm out to 6.4 m, 8 cm to 32 m, 0.5 m to 256 m and 2 m beyond. Craters below 6 m, rocks and roughness near the camera are not in the map. The camera model, image noise and the 0.2 to 0.9 m offset from the turning axis are those of the [camera offset study](../camera_offset/methods.md). [lander.py](lander.py) paints a body 7 m high at 12 to 60 m, poles, boxes and a standing figure into the same frames. Their shapes and distances are drawn from round numbers and no Apollo photograph was used.

Every region has eleven sites at least 600 m apart. The listed coordinate of a site is moved by up to 50 m in a random direction. The other ten sites are the wrong candidates.

## Skylines and links

Skylines, features and image links come from the unchanged code of the camera offset study. Two rules are new. Columns far above a robust line through the skyline of a view are dropped, which removes most of the lander and equipment ([locate.py](locate.py)). A link is dropped if it would tip the leveled skyline of one view against the next by more than 12 degrees, which suits flat ground only ([relevel.py](relevel.py)). Both were developed on regions 1 to 6. The same program processed the film without a map. Before the freeze the Apollo program was run once with every skyline mirrored, to measure its run time. It printed no scores.

## Matching

For each candidate, [near.py](near.py) computes the skyline of the map every half degree at 177 positions, an 8 m grid within 60 m of the listed coordinate that includes the coordinate itself. The camera is 1.55 m above the ground. The program keeps the range of the ground that forms the skyline at each azimuth.

All views in one linked group share a heading and a tilt, and all groups share the position. The error of a column has the variance

    s0^2 + (s1 / range)^2

with s0 = 0.04 degrees and a map error s1 of 0.4 m, so near ground counts for less. Each view may tilt by its own error (0.4 degrees SD) and turn by its own error (1.5 degrees). A first pass scores all positions and headings with Fourier transforms. A second pass evaluates the best ones bin by bin with 5% false columns. The evidence of a view is bounded, so one bad view cannot decide the panorama. The score of a site is the average over positions, and an output multiplier and a softmax give probabilities.

The control without near ground uses the same search but ignores relief within 500 m of the camera when it predicts the skyline. The control at the listed position uses one position. For panoramas with six views, the frames nearest to six equal steps through the sequence are used.

The filter and the soft solver of the camera offset study run as frozen there ([baseline.py](baseline.py)). They use six views and the listed coordinates, and their settings were fitted on polar terrain.

## Apollo maps

[amaps.py](amaps.py) puts the NAC terrain model of each mission on a grid with 2 m cells (4 m for Apollo 17) and fills the rest from SLDEM2015. Where the skyline comes from SLDEM2015, s1 is 3 m. Candidates, focal lengths and photographs are those of the [last study](../measured_focal/methods.md).

## Statistics

A decision counts if the true site has the single highest score. Intervals come from 20,000 resamples of sites within regions, and a second set resamples whole regions. No interval is given for Apollo 11 and 12, because their twelve panoramas come from three stations.

## Analyses after the freeze

These explain the result and changed no setting.

- [posthoc.py](posthoc.py) measures how far the observed skyline lies from the map at the best position and heading at the true site ([residuals](residuals.csv)). It favors small values because the best position is chosen first.
- [unlinked.py](unlinked.py) repeats the calibration panoramas with the image links broken into runs of one to four views, or removed ([output](unlinked.csv)). The runs leave 3 to 12 groups per panorama.
- [place.py](place.py) compares the position found on Apollo 11 with the [camera stations](https://www.nasa.gov/wp-content/uploads/static/history/alsj/a11/a11PanCameraStationLocs.html) that Pustynski and Jones measured from the photographs, and on Apollo 12 with the clock position in the name of each panorama ([output](place.csv)). Twelve o'clock is taken as the side of the ladder, [about 25 degrees north of west](https://en.wikipedia.org/wiki/Lunar_Panoramic_Photography_-_Apollo_12). If it is due west, as a [journal comment](https://www.nasa.gov/wp-content/uploads/static/history/alsj/a12/a12.tvtrbls.html) has it for this landing, the same four panoramas agree, within 18 degrees. It then scores Apollo 11 again with the camera at the published place.

## Reproduction

    sh fetch.sh                                             # terrain models and LDEM strips into src/
    gcc -O3 -march=native -shared -fPIC -o stamp.so stamp.c -lm
    python scene.py data 21 22 ... 30                       # from the tools of the camera offset study
    python lander.py data 21 22 ... 30 && python relevel.py data 'obs*' 'gear*'
    python run.py test 21 22 ... 30
    python bank.py 21 22 ... 30 && python baseline.py test 21 22 ... 30
    python amaps.py 11 12 14 15 16 17 && python film.py film new known15 known16 known17 && python relevel.py film 'new*' 'known*'
    python apollo.py new && python apollo.py known
    python report.py test && python report.py apollo && python audit.py

report.py and audit.py read only files in this repository ([printed tables](report.txt)). `python freeze.py check` verifies the frozen files. Rendering used 20 CPU processes and took about two minutes per region. Matching used one GPU.
