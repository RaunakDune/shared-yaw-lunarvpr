# A filter over uncertain camera orientations

## Measurements

A sweep has six scoring views at frames 0, 4, ..., 20 of 24, or at the six equally spaced film indices used before. The candidate horizons, edge detections, confidence threshold of 0.1 and image links come from the [persistent](../persistent/methods.md) and [verification](../verify/methods.md) studies. C_i maps camera rays into the world and a link measures U_ij = C_i^T C_j. For orientation R and station s a view has the bounded score f(R, s) in [0, 32] of the [shared trajectory study](../trajectory/methods.md), without its tilt prior.

## Link errors

[links.py](links.py) fits the error of a measured rotation on the training blocks, where truth is known. The error is a 3-vector in degrees with a mixture of a tight Gaussian, a loose Gaussian and a uniform failure with declared probability 0.01. The tight scale depends on inlier count, stride, the residual of the link, and a gate on the sweep's median match residual. The gate separates cameras that only rotate from cameras whose eye also moves. Links with fewer inliers have larger loose weight.

Translation, focal length error and gyro bias persist over a sweep. They are represented by one relative scale on the measured angle for vision and by a heading-rate bias for the gyro. The gyro bias posterior is estimated from the difference between image and gyro increments with outlier weights. [drift.py](drift.py) selects the mean and spread of the persistent scale and a variance inflation of 2.8 by the predictive density of keyframe rotations on the training blocks. A first grid of means .012, .018, .024, spreads .006, .012, .02 and inflations 1, 2, 4 ended on its edge and the script holds the refined grid. The inflation is needed because errors of neighboring links are correlated.

Within each keyframe interval every one- and two-step image link enters a rotation average. Leave-one-out residuals update the probability that a link is tight, loose or failed. Enumerating those states gives a two-component Gaussian mixture for the interval rotation and the probability that nothing connects its ends.

## Filter

For each station and each of 720 headings, a robust fit gives the pitch and roll that best match the candidate horizon. A 7 by 7 box with steps of 0.3 and 0.6 degrees around that ridge carries the orientation state. The likelihood ratio of a view is exp(b(f - 32)), smoothed over the box by a map slack of .7 N(0, s^2) + .3 N(0, (3s)^2). A view may instead be bad, with constant ratio exp(b(c - 32)). Occlusion by near relief and wrong edge detections produce such views. At the true station and heading the true tilt lay outside this box in 31% of fixed-eye views at 86 N and 6% at lower latitudes ([failures.py](failures.py), training and calibration blocks).

The state at view j starts from a normalized prior, uniform in heading with pitch N(-12, 9^2) and roll N(0, 6^2), or continues from the last good view i through the link mixture. The recursion sums over which earlier view was the last good one:

    a_j(R) = L_j(R) [ prior(R) prod_{v<j} phi + sum_{i<j} prod_{i<v<j} phi { (1-e_ij) integral a_i(R') p(R | R' U_ij) dR' + e_ij m_i prior(R) } ]
    Z = prod_v phi + sum_j m_j prod_{v>j} phi,   m_j = integral a_j.

e_ij is the probability of a broken connection, so a failed link restarts the orientation from the prior and keeps the station. Five Gauss-Hermite nodes integrate over the persistent drift state shared by all links. The station posterior is the normalized a log Z under a uniform station prior. Without links the model reduces to a product of independent views. With exact links and no bad views it reduces to a rigid trajectory.

This is generalized Bayesian inference. The view score is a similarity with a fitted weight and neighboring images share terrain, so b, c, s and a are fitted by log loss and the posterior is judged by held-out calibration.

## Fitting

[fit.py](fit.py) runs coordinate descent on mean station log loss over the 256 training sweeps, with visual and fused links weighted equally. It selected b = 2, c = 20 and slack of 0.2 degrees in heading, 0.1 in pitch and 0.2 in roll. The calibration blocks select the output multiplier. The model without links gets its own fit. [refit_controls.py](refit_controls.py) gives the previous solver, rigid trajectory and independent integrals the same treatment. The archived settings of those methods are kept as separate rows.

The lattice was checked by doubling the heading count, halving the tilt step, widening the tilt box and using nine or one drift nodes on 32 training sweeps. Two decisions changed, both from widening the box with visual links.

## Rendering

[scene.py](scene.py) executes the archived renderer's helpers. The fixed-eye arm repeats its random draws, and a block rendered with the old seed matched all 24 archived image digests. In the moving-eye arm the optical center swings on a radius drawn from 0.2 to 0.6 m with 0.12 m of wander per axis and 0.04 m of bob, focal length varies by 1% and the principal point by 4 pixels. Each new eye has its own first-hit table, so near ground shows parallax. These numbers are assumptions about a hand-held or chest-mounted camera and were not matched to Apollo residuals.

## Checks made after the test

None of these changed a setting. [posthoc.py](posthoc.py) compares station evidence with links kept, removed and reversed. [posthoc_scores.py](posthoc_scores.py) tabulates view counts, confident errors and hindsight multipliers. [loop_closure.py](loop_closure.py) multiplies the archived one-step rotations of an Apollo panorama, including the step from the last frame to the first, and takes the vertical component of the residual rotation in the direction of the turn. A ring is complete when every step has at least five inliers. The closing scale s divides each rotation angle by 1 + s until that component is zero. On a synthetic ring inflated by .100 it returned .098. The exploratory replay corrects every link of a panorama with its own s, or with the median of its mission, and sets the persistent scale mean to zero.

[bands.py](bands.py) matches the source photographs again with the archived detector, reproduces the archived links, and fits each pair separately from features in four bands of depth below the detected skyline. It also refits the rings at rescaled focal lengths. [band_table.py](band_table.py) prints the tables from the archived fits. [link_disagreement.py](link_disagreement.py) compares linked skyline poses at the true station before and after the scaling. It uses station labels.

## Reproduction

With Python 3.11, NumPy, SciPy and g++ run from this directory:

    sh build.sh
    python checks.py
    python links.py && python drift.py
    python cache.py data cache 101 102 103 104 105 106 107 108 121 122 123 124
    python fit.py fit.json && python refit_controls.py refit_controls.json && python configure.py
    python ablate.py ablation.csv
    python test.py 201 202 203 204 205 206 207 208 209 210 211 212 15 16 17
    python report.py && python audit.py
    python posthoc_scores.py && python loop_closure.py && python band_table.py

report.py, audit.py and posthoc_scores.py need NumPy only and read the archived station logits in data/. Run the fit in a separate copy, since it rewrites link.json. Rendering needs the LOLA LDEM 128 strips and the original dense/ tools: from dense/ run python ../uncertain_motion/scene.py OUTPUT BLOCKS with BANDS pointing at the strips. The 83 S strip is the file band-83.img with SHA-256 ac92d9849cff8e3d67973eba2fd27e0dabd0fca3c23936f2803161b0655070d0, cut from the same product with 320 lines centered on 83 S.
