# Methods

## Simulated photographs

[photo.py](photo.py) renders the mare ground of the [last study](../flat_sites/methods.md) from a camera held off the turning axis. Four things make the light depend on direction.

- Brightness falls with the angle between the Sun and the camera as seen from the ground, with an opposition surge at small angles. The strength of both is drawn per site.
- The photographer casts a shadow on the ground, in 90% of sites.
- The lander, instruments and a second astronaut have a lit and a dark side and cast shadows. The lander stands in 60% of the panoramas.
- When the Sun is within 75 degrees of the camera axis, stray light brightens the frame and can form ghosts. It has no effect in 15% of sites.

Exposure, contrast, grain, blur and vignetting are drawn per site. The Sun stands 4 to 45 degrees high, below 15 degrees in half of the sites, on the arc of a day at the latitude of the region. A panorama has 8 to 24 frames, and 30% cover only 170 to 330 degrees.

[choose.py](choose.py) lists 140 flat places in seven strips of LDEM 128 and draws ten of them as test regions.

## Sparse links

After image matching, the sweep is cut at random places into one to six runs of neighboring frames. Links across a cut are dropped. A run can hold more than one group if the image matches had already failed inside it. "Full" links are those of the image matches alone.

## Heading from the Sun

[sunnet.py](sunnet.py) tunes two networks on 4,608 simulated photographs, a [DINOv2](https://arxiv.org/abs/2304.07193) ViT-S/14 at 294 pixels and an ImageNet ResNet-34 at 384 pixels. Each gives 72 probabilities for the azimuth of the Sun relative to the camera axis. Training varies tone, contrast, blur, grain, zoom, roll and small turns, and covers patches. The two outputs are averaged, each over the photograph and its mirror image. The hashes of the trained networks are in [networks.sha256](networks.sha256). The files are too large for the repository.

[sun.py](sun.py) computes the Sun's azimuth at the landing site from the mission time of each panorama. Times come from the [Apollo Lunar Surface Journal](https://www.nasa.gov/history/alsj/). At the flat sites the Sun's azimuth changes by less than half a degree during both excursions, so errors of minutes do not matter.

For a group of linked views, [joint.py](joint.py) adds up over the views

    0.7 log(0.7 x 72 x p(azimuth of the Sun - heading of the view) + 0.3)

at 720 headings of the group and normalizes the result. This prior is added to the log score of every heading in the matcher of the last study. The numbers were fitted on 760 frames of the last study's renderer ([fit.py](fit.py)). The lowest loss, 4.10 bits per group, has no allowance for useless photographs. The values used are the most cautious ones within half a bit of it (4.57 bits). Without the Sun the loss would be 9.49 bits.

With the prior set to zero the program repeats the archived scores of the last study exactly ([same.py](same.py), 22 panoramas).

To let the Sun only join the groups, the Sun's azimuth is treated as unknown. The scores are averaged over 36 values of it, 10 degrees apart. This control was run with sparse links and all views only.

## Unscored panoramas

The [eight panoramas](pans.json) of Apollo 12 were taken at Middle Crescent, Head, Bench and Sharp craters, on the way to Sharp, and south of Halo. The scans come from the [archive used before](https://tothemoon.im-ldi.com/) and went through the same processing, skyline and matching code ([film2.py](film2.py)). Camera positions were read from the marks on the [planimetric maps](https://www.apollojournals.org/alsj/a12/images12.html) by Brian McInall, which have a 10 m grid. The panorama at the ALSEP, read in the same way, lies 3 m from its position in the photogrammetry of [Pustynski (2021)](https://doi.org/10.1016/j.pss.2020.105133). The two Middle Crescent panoramas are 11 m apart and share one listed position, as do the two at Sharp.

The decoys are the ten drawn for Apollo 12 in the [film study](../measured_focal/methods.md). None lies closer than 353 m to any station. In the comparison with the other stations of the traverse, stations closer than 100 m to the true one are left out. The way to Sharp and Sharp itself are 45 m apart.

## Statistics

As in the last study. A decision counts if the true site has the single highest score. The output multiplier of each method was fitted on regions 11 to 14 with sparse links.

## Analyses after the freeze

They explain the result and changed no setting.

- [headings.py](headings.py) compares the network's headings with the camera azimuths that Pustynski measured at Apollo 12 ([data](apollo12_cameras.csv), from [doi 10.17632/hjh2wm3r5k.3](https://doi.org/10.17632/hjh2wm3r5k.3), CC BY 4.0), and with the image rotations between linked photographs on all film ([output](headings.txt), [table](headings.csv)).
- [simerror.py](simerror.py) measures the same error on 1,700 photographs of the simulated test regions ([output](simerror.txt)).
- [bend.py](bend.py) fits one constant B per film so that the headings of linked photographs agree with their image rotations. The found azimuth of the Sun relative to the camera is taken as true - B sin(true). No map, station or measured heading enters ([output](bend.csv)).
- [widen.py](widen.py) scores the film again with headings corrected by B and an error of 6 degrees, and with uncorrected headings and an error of 14 degrees ([again.csv](again.csv), [again.py](again.py)).
- [positions.py](positions.py) compares the camera positions that the search without the Sun finds with the measured ones ([output](positions.csv)).

## Reproduction

    python photo.py views data 101 ... 108 113 114          # from the tools of the camera offset study
    python photo.py sweeps data 1 ... 6 11 ... 14 31 ... 40
    python sunnet.py train 0 && python sunnet.py train 1
    python other.py && python fit.py sun && python fit.py write
    python sunnet.py sweeps data REGION...                  # after ../flat_sites/relevel.py
    python run.py calibration 11 12 13 14 && python fit.py calibrate
    python run.py test 31 ... 40
    python sun.py EPHEMERIS && python film2.py eva2 && python film2.py images && python sunnet.py film
    python apollo.py eva2 && python apollo.py new && python apollo.py known
    python report.py test && python report.py apollo && python audit.py

report.py and audit.py read only files in this repository ([printed tables](report.txt)). `python freeze.py check` verifies the frozen files. Rendering used up to 30 CPU processes. Training took 40 minutes and scoring about an hour on one GPU.
