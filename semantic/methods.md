# Terrain evidence and solar transfer

The method compares physical structures predicted from an elevation model with local oriented contrast in the photograph. It does not assign pixel-level semantic classes to Apollo features. A bright rim, shadow or boulder can give similar contrast. The validation therefore includes reflected terrain, a skyline baseline and paired changes of illumination.

## Matched lighting

For each of eight terrain blocks we render twelve views at each of twelve sites. [The renderer](relight.py) first reproduces the archived panorama image hash under the original illumination. It then changes solar elevation to 8° or 28° and uses the original randomly drawn azimuth or its opposite. It recomputes shadows and incidence. Terrain perturbations, observer coordinates, camera orientations, albedo patterns, occlusions and camera noise remain fixed. The four versions are paired observations, giving 48 site indices per split within four geographic blocks. The simulator uses approximate shadow casting and procedural albedo. These are controlled DEM renders, without generative image enhancement.

## Film controls

The primary Apollo input removes a disk of radius 15 pixels from the 512 × 512 frame at each of 25 grid intersections. The same nominal mask geometry is used for synthetic imagery. Rectified frames use 10 mm spacing and a 54 mm field on film. On other scans the [lattice estimator](film.py) measures thin dark strokes in both directions and fits a common pitch and center. Weak detections revert to the nominal lattice. Six local Apollo 15 examples were inspected or used to check mask placement before freezing. They supplied no station results. The estimate is approximate, especially on rotated or cropped scans.

Masked regions are inpainted before horizon extraction. Skyline samples near the disks receive zero weight. Internal landmark responses exclude the disks and a surrounding buffer. The entire skyline fit and terrain comparison are repeated with intact frames and with displaced disks of the same number and radius. Existing geometric rectification is shared. The controls test dependence on visible marks and loss of image area, not dependence on the earlier calibration of camera intrinsics.

## Scoring

For each image and candidate station the [perspective solver](../TerrainPose/solver.cpp) searches 720 headings and refines pitch and roll. Images below 0.1 mean skyline confidence supply no evidence. Only the best pose at the station center is used. The internal score therefore depends on skyline alignment even in the terrain-only arm. The [terrain renderer](../dense/terrain.py) uses a local Apollo 15 terrain overlay and regional grids for Apollo 16 and 17.

Let a and b be image derivatives after smoothing. The detector computes the contrast tensor

    (a² + b², a² − b², 2ab) / (a² + b² + local mean power + 1.5).

The last two terms encode twice the edge angle. Negating both derivatives leaves all terms unchanged. This is exact contrast-reversal invariance. A moving cast shadow can change edge position and orientation. Two smoothing scales are summed before subtraction of a broader local average.

Three map cues contribute at the same camera pose.

* Occluding boundaries use jumps in log depth and their orientation.
* Surface folds use spatial changes in the three components of the DEM surface normal. A structure tensor supplies the axis. Strong depth jumps are suppressed in this channel.
* Candidate rims use elevated annuli around local depressions and score unsigned contrast. They are terrain hypotheses without verified crater identities.

The first two channels add oriented alignment to unsigned contrast. Ranges are weighted by r/(r + 180 m), with a support floor of 12 in the pooling denominator. The comparison excludes the sky, skyline neighborhood and near-mask pixels. The mirror control reflects terrain channels horizontally and transforms their axes while leaving the image and skyline unchanged.

Within each frame center each cue across candidate stations, sum over the known panorama and divide by the square root of its frame count. Normalize by calibration RMS and clip to ±5. For nonnegative weights w, standardized features x and candidate logits z = x·w, minimize

    mean station log loss + 0.015 ||w||² / 2
    + λ mean[(z − mean_light(z))²] / 2.

The last average covers corresponding candidates and panoramas under all four lights. λ = 0.1 except in the ordinary combined model where it is zero. All model weights are fitted separately, apart from the mirror control which reuses the primary weights. Training uses even blocks only. No test labels enter pose estimation or fitting.

## Reproduction

Use Python 3.11+ and NumPy in this directory. The compact scene archives include cue scores, pose hypotheses, visibility, lighting or mask metadata, and input image hashes.

    python checks.py
    python study_sun.py
    python audit_sun.py
    python stability.py

To repeat calibration use study_sun.py fit in a separate copy without freeze.sha256. The numerical and fixed-pose audits were added after freezing. The paired intervals are descriptive station resamples. Spatial dependence and the small number of blocks limit generalization.

For image-level replay, use the [dense setup](../dense/README.md) on Linux including external terrain, rasterio, scans and the compiled solver. Put the panorama pset and spectral links archives in dense. Run from dense with six OpenMP threads and one BLAS thread.

    python ../semantic/relight.py 0 2 4 6
    python ../semantic/collect.py 0 2 4 6
    # Fit in a separate copy, then freeze before computing evaluation scores.
    python ../semantic/relight.py 1 3 5 7
    python ../semantic/collect.py 1 3 5 7 15 16 17
    python ../semantic/fixed_pose.py

The original job used CPUs on Joshi. Calibration scenes used the nominal simulation mask before adding the unrectified Apollo lattice branch. That branch does not alter simulation processing. Archive byte hashes may change on regeneration. The freeze covers calibration measurements and the listed sources, excluding external images, rasters and binaries.
