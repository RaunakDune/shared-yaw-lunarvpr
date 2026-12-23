# Position fitting and held-out scoring

## Inputs and partitions

Each query supplies eight distinct frame slots in acquisition order. On the [dense synthetic benchmark](../neighborhoods/README.md), use 32 × 32 eight-bit interiors and stored masks. Regenerate only the map-side elevation perturbation from the recorded seed. The simulation exposes a relative orientation measurement derived from perturbed simulator attitudes. Subtract the simulated global heading to express this measurement in the panorama frame. For an independent frame heading, match its own 30° section of the noisy 240° profile against the map skyline at half-degree intervals. That section covers less than the camera field of view.

On Apollo we reuse the [masked film extraction](../inverse/README.md) and eight distinct frame indices from each archived camera file. The interior mask excludes sky, inpainted fiducial cells and their immediate gradient neighborhood. For each candidate the primary analysis uses the strongest masked single-frame horizon pose at the station center. A frame's interior does not determine its rotation. Both datasets start at the station center for the primary analysis. Local terrain has 2–5 m sampling. Candidate identities are available only as map entries during inference.

Split frames 0,2,4,6 from 1,3,5,7 and separately split 0–3 from 4–7. Each set of four alternates as fitting and scoring set. Hold-out refers to the interior image evidence for the position and lighting fit. Adjacent photographs may see some of the same ground. A held-out frame still supplies a skyline-derived orientation and the independent baseline uses the entire panorama. Only the rendering-only comparisons exclude the baseline logits.

A secondary analysis (cond) uses rotations estimated jointly across all frames, along with the previous discrete pivot offset on Apollo. Its position estimates are additional shifts relative to that offset. Full-panorama pose information can pass between folds in this analysis. The fits protocol is the primary test.

## Offset and solar inference

For each candidate we fit a shared east/north displacement x in meters at a fixed eye height of 1.6 m above the local elevation. Rays intersect the surface at the first crossing bracketed by 44 logarithmically spaced distances from 0.55 to 96 m. We linearly interpolate the crossing within the selected bracket. The discrete bracket is recomputed after every step. Within a bracket the derivative includes the eye height, terrain intersection and sampled surface normal.

For each Sun direction s, the agreement A(x,s) averages four per-frame values. These combine 75% local brightness correlation with 25% depth-edge correlation, weighted by valid support. We use a softened incidence response with exponent 0.7, eight azimuths 45° apart and elevations of 8° or 28°. This local model omits cast shadows. There is no fitted change in camera angle or map geometry.

For a vector of 16 scores define

    L(A) = log[Σ_s exp(24 A_s) / 16] / 24.

Maximize L(A) − 0.025 ||x / 15||². Begin at the best of 25 points on the Cartesian product of −14, −7, 0, 7 and 14 m. Adam takes eight updates with step size 0.85, clipping each coordinate to ±16 m. Keep the best penalized iterate including the initial point. These are continuous, locally refined estimates. There is no guarantee of finding a global optimum or of sub-meter accuracy.

Let B(x,s) be the agreement on the four other frames at the frozen x. The predictive score is

    H = L(A + B) − L(A).

Equivalently it is the scaled log average of exp(24 B_s) under training weights proportional to exp(24 A_s). This is a generalized predictive score based on correlations. It is not a calibrated image probability. We never update x from B. The controls repeat this calculation at zero and at the grid optimum with their own fitting solar weights. Each frame is scored once per partition. Average the four directional scores before station ranking.

## Calibration and inference

Use the same six simulation calibration regions as the neighborhood study. The synthetic baseline is 16 times the local horizon score. The Apollo baseline is the archived simulation-calibrated pivot logit. Choose the added weight for H by minimum mean station log loss over 144 calibration queries. Both pose protocols selected 16. Use that coefficient for matched center, grid and continuous comparisons. Independent center calibration selected 4 in the primary protocol and 1 conditional on shared poses. The center-only, grid-only and continuous-only rows omit baseline logits. They retain the orientation information specified above.

For the margin diagnostic, first average held-out interior evidence over folds for every station. Subtract the largest wrong-station value from the labeled station value. Offset error on simulation is mean Euclidean distance from the fitted position to the true observer across folds. Disagreement measures the distance between positions obtained on opposite halves, averaged over the two partitions. We have no comparable exact camera-center labels on film.

The intervals use 20,000 resamples of stations within each region or mission. Average repeated panoramas within each station before resampling. These are descriptive intervals conditional on the evaluated regions. Exact station ties count as misses. The validation regions and Apollo missions have appeared in prior experiments.

## Replay

Run `python -B score_cv.py` and `python -B audit.py` in crossview/ with Python 3.11 or later and NumPy. To refit the weights run `python -B score_cv.py train` in a separate copy without freeze.sha256. The fold archives contain one array indexed by query, candidate, fitting fold, estimator (center, grid, continuous) and field (east, north, 16 fitting scores, 16 scoring scores). The audit checks that the reciprocal center scores agree, the training objective never decreases across estimators, and prior decisions and confidences reproduce.

For fresh GPU extraction use the Linux layout described in [the benchmark](../neighborhoods/methods.md) and [the masked inverse study](../inverse/README.md). Keep the local Apollo cutouts in discriminate/, camera files in inverse/, synthetic source windows and block archives in neighborhoods/. From dense/ run each of `../crossview/position.py` and `../crossview/conditional.py` with Python and the region numbers as arguments. Use 0 1 3 5 7 9 for calibration and 2 4 6 8 10 11 15 16 17 for evaluation. Copy the resulting fits and cond archives here. The original extraction used at most two Joshi GPUs. The raw film and source map files are external to the cached replay.
