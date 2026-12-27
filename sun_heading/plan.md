# Does the Sun's direction join the views of a flat site?

Written before any test region was rendered, before the network saw an Apollo photograph and before any Apollo panorama was scored with it.

## Question

The [last study](../flat_sites/README.md) searched the camera position on simulated mare and identified flat sites there, but not on Apollo 11 and 12. Half of those twelve panoramas fall into three or more groups of views that image matches do not join, and cutting the simulated links the same way removed most of the gain. The Sun gives every photograph a heading of its own. The time of a photograph fixes the Sun's azimuth on the ground, and shading and shadows show where the Sun stands relative to the camera. We test whether this heading restores the gain when links are as sparse as on flat Apollo film.

## Simulation

[photo.py](photo.py) uses the mare ground of the last study and adds what makes light depend on direction: brightness by phase angle with an opposition surge, the shadow of the photographer, equipment with lit sides and shadows, and stray light near the Sun. All strengths come from wide ranges of round numbers. The Sun stands 4 to 45 degrees high. Panoramas have 8 to 24 frames, and 30% of them cover only 170 to 330 degrees.

Links are sparse. The sweep is cut at random places into one to six runs of neighboring frames. The flat Apollo 11 and 12 panoramas have one to six linked groups. This count comes from image matching alone and is the only property of Apollo film used in the design.

| Regions | Use |
|---|---|
| 101 to 108 | single photographs for training the network (4,608) |
| 113, 114 | check of the network during training |
| 1 to 6 | choice of the weight of the Sun, 66 panoramas |
| 11 to 14 | uncertainty of the network and output scale, 44 panoramas |
| 31 to 40 | test, 110 panoramas |

Regions 101 to 114 lie at the centers of regions 1 to 6 with other craters. The test regions were drawn at random by [choose.py](choose.py) from flat ground at least 100 km from every region used before.

## Method

[sunnet.py](sunnet.py) turns one photograph into probabilities for 72 azimuths of the Sun relative to the camera axis. It averages a DINOv2 ViT-S/14 and a ResNet-34, both tuned on simulated photographs. [joint.py](joint.py) turns the probabilities of the views in a linked group into a prior on the group's heading and adds it to the matcher of the last study. Without the Sun the scores are exactly those of that matcher.

The network's uncertainty is not taken at face value, because film differs from any simulation. Its temperature, the share of photographs without information and the weight of repeated evidence are fitted on frames of the last study's renderer, which the network never saw. Among all values within half a bit of the best, the most cautious are used ([fit.py](fit.py)).

## State at the freeze

On frames of the training and calibration panoramas, which the network had not seen, the median error of the Sun's azimuth is 1.3 to 1.4 degrees and 90% of errors are below 4 degrees. On the last study's renderer it is also 1.4 degrees. On regions 1 to 6 with sparse links the search with the Sun identified 65 of 66 panoramas and the search without it 60 ([scan](scan.csv)). A weight of 1 for the Sun follows from Bayes' rule. A weight of 2 gave the same count and a log loss lower by 0.014 bits, and we keep 1. These panoramas are close to the ceiling, so the simulated test can only show a small gain in accuracy.

## Test on fresh simulation

Primary comparisons, on the 110 panoramas with sparse links and all views:

1. position search with the Sun against the same search without it
2. position search with the Sun against the Sun at the listed coordinate only

Controls and secondary results: the Sun turned by 180 degrees, true headings, the Sun with unknown azimuth so that it only joins the groups, links that are not cut, and six views. We report unique top choices, log loss and Brier score with 95% intervals from 20,000 resamples of stations within regions and of whole regions. A comparison is supported if the interval for accuracy or log loss excludes zero in favor of the first method and the other point estimate is no worse.

## Apollo

**New flat film.** Eight panoramas of the second Apollo 12 excursion and of Middle Crescent crater have not been scored in any study here ([list](pans.json)). They come from six stations 215 to 430 m from the lunar module. Each is compared with its own station and the ten Apollo 12 decoys of the earlier studies, and with the other stations of the traverse that lie more than 100 m away. This is the final test on film. With eight panoramas only a large effect can be seen, so we report counts and no interval.

**Replay.** The twelve panoramas of Apollo 11 and 12, the other 17 of the [film study](../measured_focal/README.md) and the 52 known panoramas of Apollo 15 to 17 follow with the same candidates as before.

The new photographs were looked at once, to check their crops, after the simulation was written. The Sun network had not been run on any Apollo photograph when this plan was frozen. Nothing changes after the freeze. Later analyses will be labeled. One of them will compare the network's headings with the camera headings that [Pustynski](https://doi.org/10.17632/hjh2wm3r5k.3) measured at Apollo 12.
