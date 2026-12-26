# Methods

## Focal length

The film scans are 1,100 pixels wide and cover the full 70 mm strip. The camera's glass plate puts crosses on the film 10 mm apart. On processed frames with a clear pattern of crosses, their spacing and the logged crop give the resolution of the scan. The median over the clear frames of a mission is 15.49 to 15.67 pixels per mm, and 5 to 95% of frames lie within about 1% of it. Earlier studies cut a square of side `side` from the scan, removed an inset on each edge, and resized it to 512 pixels. The focal length of a frame in pixels is

    f = 61.1 mm x (pixels per mm) x 512 / (side - 2 inset)

[calibrate.py](calibrate.py) applies this to 1,152 ordinary crops ([summary](focal.csv)). Another 353 frames were rectified from raw scans, span 54 mm and use 579.3. Nineteen frames, eleven of them from Apollo 15 to 17, had been cropped with a wrong square and differ from the usual scale by more than 8%. Their scale is now right, but the optical axis may still lie away from the image center.

The last study took one median per film magazine. For 69% of the ordinary crops the two rules differ by less than 1%. On Apollo 14, where the crops come in two sizes, the difference reaches 3%.

## Rerun

[tree.sh](tree.sh) makes a working copy of the original extraction programs and [patch.py](patch.py) edits the copy so that every program reads the focal length from one table. The original directories are not written. Skylines, ridges, rims, image rotations, point tracks and matches between panoramas are extracted again, because rays and rotations depend on the focal length. [photos.py](photos.py), [desp.py](desp.py) and [dense_scores.py](dense_scores.py) cover single photographs, DESPINA and the dense learned model. [rescore.py](rescore.py) loads each study's own code and fitted settings and scores the stations.

With the old focal length the masked panoramas, the unmasked pivot model, the dense model, DESPINA and the six-view methods repeat their archived scores to 1e-5 or better. On unmasked Apollo 15 and 17 the graph and bundle differ by up to .66 in log score because the image matching was repeated, and every decision is the same.

[posthoc.py](posthoc.py) was added after the freeze. It repeats the first pose graph with new image matches and the 180 degree control of the contrast study with the weights of its aligned model. With the old focal length both match the archive (49 and 43 of 52).

## New panoramas

[panoramas.py](panoramas.py) lists every panorama of at least six frames that was taken from one standpoint, has a published station position and is in the scan archive used before. Station positions of Apollo 11, 12 and 14 and of the lunar modules come from the [LROC list](https://lroc.im-ldi.com/data/support/downloads/2016_LROC_Coordinates_of_Human_Features.pdf), the others from the station maps of the [Apollo Analyst's Notebook](https://an.rsl.wustl.edu/). [newfilm.py](newfilm.py) masks the crosses, finds the skyline and estimates both kinds of image link with the unchanged code of the camera offset study. It reads no map and no station.

[maps.py](maps.py) computes horizons every 0.1 degree for a camera 1.6 m above the ground, from the [2 m NAC terrain models](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DATA/SDP/NAC_DTM/) and SLDEM2015 out to 45 km. For the Apollo 15 and 17 candidates it reproduces the archived horizons. Ten decoys per mission were drawn at random for Apollo 11, 12 and 14 inside the NAC model, within 6 km of the lunar module and at least 600 m from every station and each other. The order of the candidates was shuffled for scoring.

## Statistics

A decision counts if the true station has the single highest score. Intervals come from 20,000 resamples of whole stations within missions. Before and after are compared on the same views, maps and candidates. For photographs the solver score is no probability, so no log loss is given.

[contrasts.py](contrasts.py) was added after the freeze. It compares each method with the skyline score of the same study before and after, and measures complete turns with the scan scale. The turns use the walk chosen with the magazine scale.

## Reproduction

    python calibrate.py                     # needs the crop log of the processed frames
    python maps.py SRC                      # NAC terrain models and regional.py strips
    sh tree.sh new                          # then measure_pose.py, measure.py and ms_collect.py in the copy
    python newfilm.py known15 known16 known17 new
    python score.py known scan && python score.py new
    python rescore.py INPUTS new && python posthoc.py INPUTS new
    python report.py all && python contrasts.py && python audit.py

report.py, contrasts.py and audit.py read only files in this repository. The image inputs of rescore.py are too large for it and are identified by their hashes ([old](inputs_old.sha256), [new](inputs_new.sha256)). `python freeze.py check` verifies the frozen files. Scoring used CPUs, and the dense learned model used one GPU for less than two minutes.
