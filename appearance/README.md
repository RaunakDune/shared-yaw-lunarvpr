# Appearance-conditioned landmark discovery

The joint model recognized **47 of 52 Apollo panoramas**, one more than the independent camera model. Removing two nearby keypoint matches from a single Apollo 15 image pair erased that correction. A stricter rotation check scored 45/52. These experiments give no robust evidence that continuous descriptor weighting or joint pose updates improve station recognition.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/4544274) · [Protocol](plan.md) · [Appearance calibration](initial_grid.json) · [Rotation calibration](config.json) · [Apollo predictions](apollo.csv) · [Numerical audit](replay.txt) · [Film sensitivity](film.txt)

## Frozen station results

We used the same 1,184 Apollo photographs in 52 known panoramas at 31 stations, with candidates restricted to the known mission. The three simulation columns regroup the same images and must be interpreted separately. Lower values are better for the last three columns, all measured on Apollo.

| Method | Complete /48 | Halves /96 | Interleaved /96 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot |47|85|85|11|15|20|46|.614|.153|.060|
| Uniform weights |47|85|86|11|15|20|46|.601|.145|.073|
| Shuffled weights |47|85|86|12|15|20|47|.606|.148|.051|
| Fixed cameras |47|85|87|12|15|20|47|.602|.146|.068|
| Joint appearance |47|85|87|12|15|20|47|.606|.149|.070|
| Rotation check, uniform |47|85|87|11|14|20|45|.611|.155|.068|
| Rotation check, shuffled |47|85|88|11|14|20|45|.660|.177|.060|
| Rotation check, fixed |47|85|88|11|14|20|45|.667|.179|.063|
| Rotation check, joint |47|85|88|11|14|20|45|.670|.181|.064|

The ordinary joint model made the same station decisions as fixed cameras and shuffled weights. All 35 predictions above 90% confidence were correct, compared with 34 of 34 for pivot. Relative to pivot, the estimated change in accuracy was +1.92 percentage points and the log loss change was −.008. Paired resampling of stations within mission gave descriptive 95% intervals of [0, +5.66] points and [−.030, +.012] respectively. Sharing observations across stations limits the interpretation of these intervals.

The [earlier robust bundle](../continuous/README.md) identified 49/52 with a graph initialization and different correspondences. The [previous global discovery study](../discovery/README.md) scored 44/52. These historical pipeline results do not isolate the effect of descriptors. All three Apollo missions have been studied before. Only the current comparison was frozen.

## Why the Apollo 15 correction is fragile

Apollo 15 group 4 switched from station index 8 to the correct index 7 with 51.17% confidence. Post-evaluation diagnostics left the frozen results untouched.

* Removing matches with either endpoint within 10 pixels of a nominal film cross returned the joint model to 46/52. The rotation-verified result stayed at 45/52.
* Of 100 random deletions removing the same number of Apollo 15 matches, 95 retained the correction. Matching deletion counts within each image pair retained it only 3 times in 100. Some small pairs necessarily lose every match under this control.
* No single removal among the 49 flagged matches touching group 4 reversed the decision. The two most influential matches came from AS15-92-12420 and AS15-82-11048. Their first-image coordinates were (168.3, 165.8) and (169.3, 164.9) pixels. Deleting both changed the station 7 versus 8 log odds from +.04695 to −.00405.

The proximity test uses a 5 × 5 lattice at 10 mm spacing with the appropriate focal scale. Apollo 15 has nominal coordinates only. Apollo 16 and 17 include 143 and 210 film-calibrated frames respectively. The mask can also remove terrain. The experiment establishes sensitivity to a small image region, without identifying what physical feature generated either match.

## Correspondence and pose diagnostics

Fresh extraction yielded 418,683 detections. After descriptor screening and exclusions there were 18,220 fitting links across all 52 Apollo groups. The joint method formed 543 landmarks, including 121 spanning at least three groups. Rotation verification retained 558 links across 29 groups and formed 323 landmarks, 54 spanning at least three groups.

For the 51 panoramas with truth in the top two, the added appearance score favored the correct station 37 times and the alternative 14 times. This rarely changed the top choice. Rotation verification favored truth 18 times, disagreed 11 times and left 22 ties.

We withheld approximately one fifth of proposed frame pairs by seeded sampling and excluded all their endpoints from cross-panorama fitting. For each reserved link we projected the source ray at its DEM median range into the other camera, then averaged both directions. At the same station proposals, median angular disagreement over 5,834 tentative links was 82.50° for pivot, 82.62° for joint fitting and 82.48° after rotation verification. The tentative matches are heavily contaminated. Among the 265 held-out links passing an independent rotation check these medians were 0.355°, 0.466° and 0.512°. Apollo 17 contributed 219 of these. These are consistency measures. No surveyed Apollo camera positions or point identities were used.

In simulation we can test ray agreement where two views share a physical center. In interleaved sweeps, 94 of 105 accepted same-center joint links agreed within 0.5° under the true rotations. Rotation verification gave 65 of 69. The corresponding counts on consecutive halves were 29/32 and 29/29. Complete sweeps have no same-center partners. The diagnostic cannot establish correspondence precision between separated stations.

## Experiment

1. Re-render eight terrain blocks and load the original scans on the original server. Verify pixel hashes against the earlier benchmark. Detect SIFT independently per 512 × 512 image. Keep one orientation per two-pixel cell and apply the RootSIFT transform. Every cross-panorama match is computed anew. The earlier pivot camera proposals still use within-panorama tracks, including generated within-sweep bearings in simulation.
2. Fit a 128-word vocabulary independently to each unlabeled image collection. Use centered, normalized histograms to retrieve ten frames outside the query group. This transductive step uses test images without labels. For simulation, precompute a superset for regrouping, then reapply retrieval with the chosen grouping. Require mutual nearest descriptors, a two-sided distance ratio below or equal to .91 and at least 16 pixels of displacement. Keep up to 40 per image pair. Require ratio below .72 or ratio below .86 with at least two angular support votes.
3. Weight links by exp(temperature × score), clipping the exponent to [−4, 4]. The score is 10(.78 − ratio) + 4(.38 − distance) + log((1 + votes)/4). The stricter arm requires four mutually rotation-consistent inliers with spatial spread. Uniform and shuffled controls preserve appearance-based candidate selection.
4. Multiply appearance weights by the DEM and ray compatibility from the earlier discovery study. Normalize in both directions against competitors and a null weight of .4. Merge above .55 with one observation per panorama per landmark. Alternate three rounds with robust landmark, camera rotation and translation fitting. The partition uses hard decisions from local probabilities. Compare the top two pivot stations by mean strongest conditional match per fitting endpoint against corrected neighbors. Preserve the leading pair's combined probability. Pose diagnostics use the original pivot station choices.
5. Use complete 12-frame sweeps, two consecutive six-frame halves and two groups of alternating two-frame blocks. The last grouping increases overlap. Early simulation pilots motivated the stricter arm and third grouping. Final calibration used only regions 0, 2, 4 and 6 and equal weight per region and grouping. Joint fitting selected angular width .012, temperature 1.4 and multiplier 32. The verified arm selected .09, .6 and 8. Mean calibration loss was .478 for pivot, .474 for joint and .464 for verified joint. Regions 1, 3, 5 and 7 and Apollo were scored after publication of the freeze.

## Reproduction

From this directory with Python 3.11+, NumPy and one BLAS thread, run

    python checks.py
    python trial.py
    python audit_images.py
    python film_check.py

The included features*.npz files contain the pixel hashes, feature counts, image histograms, matched endpoint IDs, bearings, descriptor statistics and local consistency votes. The four evaluation archives store assignments, geometry, probabilities, held-out errors and logits. The audit calls pivot sky and each paired target full. In a separate copy without freeze.sha256, run fit_appearance.py to repeat calibration.

To regenerate matches, place this directory beside dense on the original Linux host. Follow the [panorama](../panorama/README.md) and [dense](../dense/README.md) setup with the external rasters, scans, pan_sim.py, ms_collect.py, pset files and spectral links in dense. From dense run ../appearance/render.py for simulated IDs and ../appearance/features.py for all desired IDs, passing space-separated integers. The original host used OpenCV 5.0.0, NumPy 2.4.6 and CPU workers. Keep even-region fitting separate from evaluation. The freeze includes the calibration measurements, code and prior manifest. Rebuilt ZIP metadata may change file hashes.
