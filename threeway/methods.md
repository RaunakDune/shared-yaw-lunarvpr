# Three-way predictive refinement

## Photograph partition

We reuse the [cross-view renderer and camera measurements](../crossview/methods.md) and the [dense simulation benchmark](../neighborhoods/README.md). For each candidate and rotation k = 0, 1, 2, 3, add k modulo eight to the following frame indices.

| Position fit A | Position fit B | Prediction |
|---|---|---|
| 1, 2, 3 | 5, 6, 7 | 0, 4 |

Each triple fits a position independently. Neither sees the prediction pair. Each image appears in the prediction set once, and the four splits share observations. The reported predictive test concerns interior evidence. Each withheld photograph supplies its own skyline-derived attitude. The separate baseline uses the full panorama. Neighboring photographs may overlap spatially. The Apollo images use the existing masked extraction and eight distinct frames. No cross-panorama links enter inference.

The same six regions supplied calibration as in the previous study. The synthetic baseline uses the existing simulation-scaled skyline scores. The Apollo baseline uses the existing pivot scores. Earlier studies examined both test sets. The new calibration and decision rule were locked before running the three-way estimator on those sets.

## Position uncertainty

For a triple, let A(x) be the vector of mean local alignment scores across 16 possible Sun directions, at offset x. Define

    L(A) = log[Σ_s exp(24 A_s) / 16] / 24
    J(x) = L(A(x)) − 0.025 ||x/15||².

The [existing estimator](../crossview/position.py) searches a 5 × 5 grid, then takes eight Adam updates within ±16 m per axis and keeps the best iterate. At the 25 grid points let q be softmax(24 J). The position spread v is the trace of the covariance around the q-weighted grid mean. For the two refined positions use weights proportional to 1/(v + 8 m²), adding a 2 m standard-deviation floor per coordinate. The fused position is their weighted average. Grid spread is a model-dependent uncertainty proxy. It does not describe all continuous posterior modes or uncertainty in the map itself.

The two reliability inputs are the Euclidean distance between refined positions and the square root of their mean v. At the labeled calibration station fit a logistic forecast of fused error at most 5 m. Inputs are standardized on calibration data. Both slopes are constrained to be nonpositive. The penalty is half the squared slope norm on summed logistic loss. We enumerate active constraints and solve each convex subproblem by Newton iterations.

The cutoff is the 75th percentile of fitted probabilities at true calibration sites, 0.29769. This selects a relatively reliable quarter of calibration fits. It makes no guarantee of 5 m precision. The two single-variable controls accept the smallest quarter of disagreements or spreads. The inference function evaluates all candidates without using labels. Correctness of the station is a conditioning assumption of the training target.

## Held-out evidence

Recompute both fitting triples at the fused offset and average their solar score vectors to obtain A. Let B be the mean score vector for the two held-out photographs at the same position. Their predictive score H = L(A + B) − L(A) retains the fitting distribution over Sun directions. The same calculation at zero offset gives H₀. Alignment is a generalized score from image correlations. There is no literal image likelihood.

For each candidate the station logit is the baseline plus w times the average of g(H − H₀) over the four splits, where g is the candidate's acceptance indicator. The denominator is always four, so rejections contribute zero. The gate only sees the fitting triples. The soft model substitutes the estimated probability for g. Absolute controls add H₀, H, or H₀ + g(H − H₀). For each row select w by minimum full-list log loss with the reliability model and cutoffs refitted leaving out the corresponding calibration region. Refit those models on all calibration regions. The matched rows use the primary positive multiplier.

The post-evaluation shared-acceptance check replaces each pair increment by the average of g_i g_j (Δ_i − Δ_j) over the same four splits, where Δ = H − H₀. It then uses the [previous projection](../neighborhoods/methods.md) with baseline posterior weights. It was not used to select or tune the primary method.

## Validation and replay

A calibration-only perturbation check inverted the two held-out images of one split. Both position fits, both grid spreads and the fusion output for that split stayed unchanged within numerical tolerance. The perturbation changed other splits that used those photographs for fitting. The audit also negates the stored held-out predictions to check gate invariance, verifies the partition and inverse-variance fusion, confirms that accepted and rejected increments sum to the ungated increment, and reproduces prior baseline decisions and probabilities.

Use Python 3.11 or later with NumPy from this directory. Run `python -B select_cv.py`, `python -B audit.py` and `python -B rivals.py`. To repeat calibration, run `python -B select_cv.py train` in an unsealed copy. The station intervals use 20,000 bootstrap draws within regions after averaging observations within station, seed 53170. They are descriptive given the small number of regions and missions.

The run archives are indexed by panorama, candidate, partition and 72 fields. These comprise two east/north displacement pairs, two grid variances, one fused east/north pair, then 16 fitting and 16 prediction scores at center followed by the same 32 fields at the fused offset. The fold CSV files summarize labeled candidates only. The full archives support analysis of alternatives.

For fresh GPU extraction use the same Linux image and terrain layout described in crossview/. Place estimate.py in threeway/ and execute it from dense/ with region numbers 0 1 3 5 7 9 for calibration, 2 4 6 8 10 11 for test and 15 16 17 for Apollo. The study used at most two Joshi GPUs. Raw scans and original terrain files remain external to the cached replay.
