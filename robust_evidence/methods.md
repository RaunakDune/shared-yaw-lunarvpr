# Robust geographic evidence methods

## Residual observation model

The [linear relief model](../relief_limits/math.md) eliminates horizontal landmark coordinates, retains connected tracks with nominal first-ray ranges of 2 to 80 m, and whitens single-ray noise and unresolved scatter. Let y be this residual vector, A the vertical displacement Jacobian, B the camera Jacobian scaled by camera prior standard deviations, and h the candidate map elevations relative to the observer. We use

$$
C=I+BB^\top+\tau^2 A K A^\top,\qquad
x=C^{-1/2}(y-gAh).
$$

K is exponential in horizontal separation with length 8 m and zero across disconnected components. The symmetric inverse square root treats row permutations equivalently. For heavy-tailed noise the choice of whitening basis matters. C describes scatter, not necessarily covariance. In particular the fitted Student t with two degrees of freedom has infinite variance.

We fit the sum of scalar log densities of x minus half the log determinant of C at the correct simulated station center. The original nominal channel uses the unit Gaussian. The scaled Gaussian selected a standard deviation of 4. Student t selected scale 1.5 and two degrees of freedom. The contamination mixture selected 80% Gaussian noise of scale 1.5 and 20% of scale 15. For the spatial Student t, the fit chose 0.15 m additional scatter and zero map gain g. Holding g at one selected 0.5 m scatter. We also refit on undisturbed simulation alone, which selected g = 0.125 and scatter 0.15 m. This last model uses the same calibration cases as all others.

These are approximate conditional residual models. Terrain hypotheses use camera orientations estimated from the same photographs. The linearization, track selection and data-dependent coordinate transformations prevent interpreting residual density as a full image likelihood. Log density is averaged per scalar within each panorama and then equally across panoramas. Its absolute value depends on units. The term null in the archived model table uses h = 0 with the same fitted scatter.

## Simulation disturbances

For each original simulated panorama we perturb a copy of the reserved tracks. We keep the earlier camera fit and skyline. Each latent point has 18% probability of a vertical displacement between 8 and 65 cm. Rays leaving the crop or blocked in a 32-sample line-of-sight test against the perturbed query surface are removed. The test uses an estimated camera height and an 8 cm tolerance. We carry over the original image residuals and add a shared per-frame displacement and occasional angular-sector shifts, then drop tracks with fewer than two views. These parameters are designed stress scenarios, not estimates of lunar rock abundance or film error rates. They alter synthetic point observations, without rendering new photographs. Original and stressed copies share geography.

## Scoring and calibration

At each site and offset we subtract the flat-template log density. For the bounded arm we sum transformed scalar changes by their original track row groups, clip each group to plus or minus one natural log unit, then sum. Whitening mixes rows, so clipping does not isolate physical tracks perfectly.

The raw score uses the station center with no normalization. For calibration divide the log score by the retained track count, then multiply by a nonnegative weight from the grid in [config.json](config.json). For fusion add the weighted correction inside the earlier pivot offset mixture. Scale selection is separate for center-only and fusion. Ordinary calibration minimizes mean station log loss. Robust calibration uses a 10% worst-case conditional label replacement objective

$$
0.9[-\log p(y)]+0.1\max_j[-\log p(j)].
$$

This guards against label contamination. It does not guarantee robustness to arbitrary changes in photographic appearance. The held-out gallery always competes as a whole without knowing the true station. A tie receives no top-one success and is counted explicitly. The all-pair check averages binary log loss against every other candidate within the mission.

The previous two-candidate diagnostic chooses the nearest alternative to the true station in nominal signal space, before comparing scores. It is not deployable retrieval. We retain the same two templates and estimate model-expected success analytically for Gaussians and with 256 synthetic draws per case for non-Gaussian channels. Model expectations use the untempered residual law. Ties receive half credit. Empirical station gains, pair diagnostics and the post-freeze sign decomposition answer different questions.

## File keys

- nominal, normal, student, mixture, spatial, fixed, clean and bounded denote the original Gaussian, fitted Gaussian, Student t, Gaussian mixture, spatial Student t, forced unit map gain, original-only fit and clipped scores.
- raw, cal and robust denote untempered, ordinary calibrated and robustly calibrated center scores.
- fusion and guard use ordinary and robust calibration inside the pivot mixture. forced uses unit fusion weight. reverse uses the reflected map with robust center weights.
- In config.json each model lists training negative log density, extra scatter, map gain and scalar noise law. Each best array lists the four score weights in the order cal, robust, fusion, guard.
