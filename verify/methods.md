# Verifying two station hypotheses

## Decision and evidence

Reuse the simulation-trained [visibility mixture](../visibility/methods.md) and [terrain proposal](../confirm/methods.md). The first five frame indices and station scores are the same in all arms. After those frames, let a and b denote the leading station and runner-up. A tied proposal cannot issue a fix. The witness index j comes from the reserved sector between 67 and 92 percent of the ordered sequence. Its expected value uses the two forecasts of skyline usability, u and v, and mean squared standardized terrain-profile difference D. We maximize

    [sqrt(u v) (1.1 - exp(-D)) + 0.25 |u - v|]
    * [0.1 + predicted probability of angular separation at a]
    * [1 - exp(-nearest index distance / (0.12 * sequence length))].

The comparison arm retains the earlier all-candidate choice of the sixth index. Neither action uses image matches to unrequested frames. Once the witness index and candidate pair are locked, the motion tracker can use auxiliary frames. Only the six chosen frames contribute geographic scores. The method assumes known panorama order, membership and candidate set.

Let z_s be the five-view log score, l_s the witness log evidence from the visibility mixture and g_s the mean rotation-consistency score at candidate s. We use the empirical Bayesian update

    delta_s = 1.22063 l_s + 0.14745 g_s
    posterior(s) = softmax(z + delta)_s
    posterior odds(a,b) / prior odds(a,b) = exp(delta_a - delta_b).

For each linked anchor i, compare measured rotation R_ij with C_i(s)^T C_j(s) for the two independently fitted skyline cameras. For the angular discrepancy d in degrees, use 1 / (1 + (d/10)^2). Average available terms. A missing link supplies no term. An empty set or invalid witness gives g_s = 0. The two coefficients are nonnegative station log-loss fits with 0.025 times the weight vector added to the gradient. This is a discriminative odds update. The shared images and terrain prevent interpreting these scores as independent physical likelihoods.

A fix needs two or more usable proposal images, a usable witness, positive log odds increment for a versus b, a unique final win for a against every candidate and posterior probability at least 0.50. The primary rule also requires every usable proposal view to be connected to the witness with a measured optical-axis separation of at least 55 degrees. These checks do not guarantee disjoint scene content. A change of winner produces an abstention. The forced score still records the updated winner with ties counted as errors.

## Image-derived rotations

[Measurement](measure_rotation.py) starts from 512 pixel images. We inpaint estimated fiducials, exclude nearby feature centers, apply local contrast normalization, and match RootSIFT rays using the [existing rotation solver](../spectral/sweep_links.py). Full descriptors may extend over inpainted regions. Descriptor pairs are tested only within circular sequence distance two. Relative rotation uses two-ray samples, inlier counting and proper orthogonal Procrustes refinement. The graph keeps at least five inliers with median ray residual at most 0.004. Each edge costs 1 plus 10 divided by inlier count plus 100 times median residual. Propagation uses minimum-cost paths. No map fit, candidate label or predicted station enters the image rotation fit.

The primary bridge condition allows intermediate images through the selected witness, starting at index zero. Charge the entire prefix even where matching fails. The strict condition restricts links to the six selected images. Partial requires separation for at least one connected anchor and checks all available angles. Ungated uses geometric evidence without requiring separation. None drops both motion evidence and separation. Fitted substitutes the older station-dependent yaw check. The simulated attitude conditions apply independent Gaussian Euler errors to each true camera at 0, 1, 5 or 10 degrees standard deviation per axis. The synthetic readings are paired across levels, with no model of drift, timing or inertial integration. They are sensor sensitivity tests only.

## Protocol and limits

Train on 168 simulated sweeps in t0, t2, t8, t10 and calibrate on 120 in t4, t9, t11. For each training sweep average the loss over the image graph and synthetic measurements at 1 and 5 degrees. On the larger pool without a connectivity requirement or motion term, the chosen threshold issued 65 fixes with six errors. No calibration sweep passed all the primary visual checks. Thus the 10 percent empirical target does not establish the reliability of the deployed rule.

The [initial freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/8043f79) preceded test extraction. A training and calibration audit exposed a difference in random sweep direction between the archived nonpolar renderer and the repository. The [amended freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/88b7dae) preceded test scoring. See [correction](correction.md) for the simulation refit. All Apollo and polar sets have appeared in previous experiments. The two polar cohorts use distinct blocks at 86 S. Each cohort contains 48 trajectories repeated at 0.15, 0.45 and 0.85 degrees. The images are simulated over measured LOLA terrain. Independent synthetic view textures, feature scarcity and the large angular step may limit correspondence. The Apollo photographs have no external attitude truth.

## Reproduce

Run python evaluate.py, python audit.py and python diagnostic.py from verify/ with Python 3.11+ and NumPy. The archived rotations, scores and maps suffice. The audit recomputes simulation training, checks sequence restrictions and repeats the action after blanking all images except the acquired five. The diagnostic is a retrospective odds-factor sweep. Intervals in paired.csv resample stations within each mission or block 20,000 times with repeat panoramas and solar conditions kept together. Differences are primary minus reference per attempt.

For image regeneration use the original Joshi image and DEM archive from the previous studies. Place the identical spectral/sweep_links.py alongside dense/measure.py and run ../verify/measure_rotation.py from dense/ with each block name. The polar renderer reconstructs the raw images, verifying the pixels against the prior archive before descriptor extraction. For a separate development copy, use t8 t0 t2 t4 t9 t10 t11 and run pair.py from verify/. Keep the archived configuration intact for test replay. Test blocks are t1 t3 t5 t15 t16 t17 p8 p9 p10 p11 f8 f9 f10 f11.
