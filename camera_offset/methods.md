# Rotations of a camera carried off the turning axis

## Camera calibration

The Lunar Surface Data Camera had a glass plate with 25 crosses, [10 mm apart](https://www.nasa.gov/wp-content/uploads/static/history/alsj/alsj-reseau.html), in front of the film. Zeiss gives a focal length of [61.1 mm](https://www.nasa.gov/wp-content/uploads/static/history/alsj/Biogon5.6_60mm_ZEISS.pdf) for its Biogon f/5.6-60 mm. [film.py](film.py) finds the spacing of the crosses on each processed 512-pixel frame on a 0.1 pixel grid, takes the median over frames with a clear pattern in the same film magazine, and multiplies by 6.11. Frames that earlier studies rectified from raw scans span 54 mm, which gives 579.3 pixels. The lens was calibrated with each camera and we use only the data sheet value. The principal point stays at the image center.

Earlier studies assumed a 49 degree field of view, or 561.7 pixels, for every frame without a raw-scan fit.

## Offset model

[offset.py](offset.py) works in units of the camera height above the ground. Camera k sits at

    c_k = kappa (sin(psi_k + alpha), 0, cos(psi_k + alpha)) + e_k

relative to the turning axis. psi_k is its heading, kappa the offset, alpha a side angle and e_k a small unsteadiness. The near ground is a plane with two slopes, one unit below the axis. A bearing x in camera i meets it at an inverse range w that follows from the camera's attitude, and camera j sees the same point along R_i x + w (c_i - c_j). Bearings above the plane's horizon are treated as distant.

Real ground has relief, so w has a relative standard deviation of 5, 10, 20 or 40%, chosen for each sweep by likelihood. An error in w moves the prediction along one known direction on the sphere. The likelihood uses that anisotropic covariance, including its determinant, and a uniform component for false matches. Leaving out the determinant biased the offset upward in development. A pivot model with free landmark depths was fitted in an [earlier study](../pivot_ba/README.md). Here no landmark is reconstructed, and each image pair gets its own rotation with an uncertainty.

All orientations of a sweep, the offset, side angle, slopes and unsteadiness are fitted together by damped Gauss-Newton steps with annealed noise. The starting point is the rotation-only solution. Then every link is estimated again from its own matches with the shared parameters fixed. The joint fit never uses the pairs that cross from the last frame to the first, so the link that closes the turn tests the model.

## Turn closure

[rings.py](rings.py) finds a closed walk around the panorama in steps of one or two frames, with the best supported links that both methods can complete, and multiplies the rotations along it. The excess turn is the vertical part of the residual rotation, signed along the direction of the turn. Both methods use the same walk.

## Simulation

[scene.py](scene.py) replaces the foreground of the earlier renderer. Ground within 6.4 m has 1 cm cells with fractal relief, pebbles and small craters, and ground out to 32 m has 8 cm cells. Rocks and craters follow inverse-square cumulative densities. In the moving arm the optical center sits 0.2 to 0.9 m from the turning axis at a height of 1.35 to 1.7 m, with a random side angle, slow drift of the feet and small unsteadiness. The ranges are assumptions about a camera held at the chest and were not adjusted to any photograph. Focal length varies by 1% and the principal point by 4 pixels, as before.

The earlier renderer added terrain heights to the lunar radius in single precision, which rounded them to 12.5 cm when it intersected camera rays with the ground. That flattened most foreground relief and is corrected here. Skylines formed at kilometers of range are not visibly affected.

## Filter and controls

The [trajectory filter](../uncertain_motion/methods.md), the soft solver and the rigid trajectory are unchanged. [train_links.py](train_links.py) fits a separate error model to each kind of link, and [fit.py](fit.py) fits all settings on the training blocks. For offset-aware links the predicted standard deviation takes the place of the match count, and the fitted offset that of the match residual. The calibration blocks set an output multiplier and a safety share of sweeps that carry no information. The share came out as zero for every method.

## Checks after the test

[posthoc.py](posthoc.py) compares the filter's evidence for every station with and without links, and repeats the filter on an orientation lattice of 1440 headings and 13 by 13 tilts. [posthoc_focal.py](posthoc_focal.py) processes the film again with a separate scale for each frame whose crosses are clear, and [posthoc_rings.py](posthoc_rings.py) repeats the closure test. [audit.py](audit.py) checks the frozen hashes, repeats the archived solver on Apollo, recomputes every posterior from the station logits, and computes the ring closures again with separate code.

## Reproduction

With Python 3.11, NumPy, SciPy and g++, build the shared libraries with sh ../uncertain_motion/build.sh. Then from this directory:

    python checks.py
    python rings.py film && python rings.py sim 401 402 403 404 405 406 407 408 409 410 411 412
    python train_links.py
    python fit.py cache && python fit.py
    python test.py 401 402 403 404 405 406 407 408 409 410 411 412 15 16 17
    python report.py
    python audit.py && python posthoc.py && python posthoc_rings.py && python focal_table.py

rings.py and report.py read archived links and station logits. Run the fits in a separate copy, since they rewrite the settings. The image matches behind relink.py are listed in match.sha256 and are too large for the repository. scene.py, film.py and posthoc_focal.py run from the original dense/ tools with the LOLA strips and the photographs. The 80 S strip is band-80.img with SHA-256 4a0b95ce6fa45901d812f8e625af196c350cec116e4e9eca72efc4df6748ed5a.
