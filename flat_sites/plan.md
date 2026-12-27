# Can nearby craters and slopes identify a flat site?

Written before any test region was generated and before any Apollo panorama was compared with a map by the new method.

## Question

The skyline methods of this repository identify hilly Apollo sites and fail at the flat landing sites of Apollo 11 and 12 ([last study](../measured_focal/README.md)). The terrain models suggest a reason. At these two sites half of the predicted skyline comes from ground nearer than about 0.9 km, some of it nearer than 200 m. Such a skyline changes when the camera moves by tens of meters, and earlier studies predicted it only at one listed coordinate. We test whether craters and slopes within a few hundred meters identify a flat site when the position of the camera is also searched.

## Simulated mare

[mare.py](mare.py) makes ground 16.4 km wide with 2 m cells on top of the real relief of a mare (LDEM 128). Craters from 6 to 500 m follow an equilibrium density of 0.02 to 0.06 D^-2 per square meter below 60 to 240 m and a steeper law above. Depths are drawn from fresh to nearly erased. Fractal relief is added below 1.5 km. The map is a blurred copy with height errors of 0.08 to 0.32 m at short scales and a few tenths of a meter at hundreds of meters. We compared its slopes with eight real mare terrain models and its errors with two models of the same ground (Apollo 15). No photograph was used for either.

[scene.py](scene.py) renders 12 to 24 frames around each of eleven sites per region at 7 to 35 degrees of solar elevation. The camera sits 0.2 to 0.9 m off the turning axis. Ground near the camera has rocks and small craters that the map does not contain. [lander.py](lander.py) adds a lander, poles, boxes and a standing figure to the same frames. The listed coordinate of every site lies up to 50 m from the true place.

| Regions | Use | Panoramas |
|---|---|---:|
| 1 to 6 | choice of settings | 66 |
| 11 to 14 | output scale and safety share | 44 |
| 21 to 30 | test | 110 |

All ten test regions are in other mare areas than the first ten ([list](regions.json)). They were chosen from the relief of LDEM alone, with less than 50 m of height variation within 8 km.

## Method

[locate.py](locate.py) predicts the skyline of the map at 177 positions within 60 m of every listed coordinate. All views of a panorama share one heading, one tilt and one position. Their relative orientations come from image matches with the camera offset model. Each view may deviate a little in heading and tilt, and columns or whole views that do not fit have bounded influence. Skyline formed by near ground is weighted by the effect of a map error at that range. The score of a site is the average over positions.

Controls use the same code, views, maps and candidates:

- **listed position only**, without the search
- **no near ground**, where relief within 500 m of the camera is ignored

The filter and the soft solver of the [camera offset study](../camera_offset/README.md) run unchanged, with six views and the listed coordinates.

## Settings

Each setting was tried at a few values on regions 1 to 6 with equipment in view, and a few combinations after that. The combination with the lowest sum of the log losses with all views and with six views was kept ([scan](scan.csv), where the row `tau=.4` holds the starting values). The output multiplier and safety share of each method were fitted on regions 11 to 14 ([config](config.json)).

## Test on fresh simulation

Primary comparisons, on the 110 panoramas with equipment in view:

1. position search against no near ground, all views
2. position search against the listed position only, all views
3. position search with six views against the soft solver with six views

We report unique top choices, log loss in bits and Brier score, with 95% intervals from 20,000 resamples of stations within regions, and again with whole regions resampled. A comparison is supported if the interval for accuracy or log loss excludes zero in favor of the position search and the other point estimate is no worse.

## Apollo

The same frozen program then runs on the 29 panoramas of the last study with the same candidates. The twelve panoramas of Apollo 11 and 12 are the target. They were scored by other methods in that study, so this is a replay, and they come from three stations only. We report counts and do not expect an interval to decide anything. The other 17 panoramas and the 52 known panoramas of Apollo 15 to 17 show whether the method keeps what the skyline score already identifies. Maps use the NAC terrain models and SLDEM2015 outside them ([amaps.py](amaps.py)), where relief from SLDEM2015 gets an error of 3 m.

Nothing changes after the freeze. Later analyses will be labeled.
