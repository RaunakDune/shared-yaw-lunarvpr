# Counterfactual predictive evidence

## Paired intervention

We reuse the [three-way protocol](../threeway/methods.md). In each of four splits two triples estimate camera position, solar geometry and uncertainty. Two other photographs score the fit. Each photograph contributes to a held-out pair once. Single-frame skyline measurements provide orientations. The separate baseline score uses the entire panorama. The experiment isolates the prediction of interior alignment conditional on these camera measurements.

Let A and B be the 16 solar alignment scores on fitting and scoring views, respectively. For L(x) = log(mean(exp(24x))) / 24, the predictive evidence H = L(A+B) − L(A) uses the training solar distribution. Evaluate it twice at station i with identical scoring photographs, first at the center and then at the fused offset. The gain g_i = H_refined − H_center includes the change in the fitted solar distribution. The event d_ij = sign(g_i − g_j) records which station gained more. A positive change can mean a smaller loss when both candidates deteriorate. This binary reduction discards magnitude.

## Conditional forecasts

The model estimates p_ij = P(d_ij = +1 given i is correct, fitting features of i and j). Evaluate it in both orientations. Seven features per candidate measure position disagreement, grid spread, displacement magnitude, fixed-center fit evidence, change in fit evidence, solar concentration (sum of squared refined solar weights), and change in solar weights (one minus the sum of square roots of paired probability products). The pair features concatenate averages, absolute differences, log(1 + distance in km / 0.1) with distance capped at 1.2 km, and signed differences. The symmetric model omits signed differences.

Fit on simulated regions 0, 1, 3, 5, 7, 9. For each query half of the weight is uniform over all rivals, half uniform among the nearest three. Within each leave-one-region-out training fold standardize by weighted mean and SD. Fit logistic regression minimizing weighted mean log loss with a quadratic penalty on slopes. Use held-out region log loss to select penalty from .003 to 3. The full model selected .03 and the symmetric model .1. Exact event ties are excluded from fitting and contribute zero to the identity score. No ties occurred during evaluation.

## From a prediction to a geographic comparison

For a positive sign, the log evidence favoring i over j is log(p_ij) − log(1 − p_ji). For a negative sign it is log(1 − p_ij) − log(p_ji). This compares the same observed event under two competing station hypotheses. It is a conditional likelihood ratio for the binary sign, not a normalized likelihood model for the photographs.

Write z_ij = logit(p_ij). The role-blind control uses z'_ij = (z_ij − z_ji)/2. Since z'_ji = −z'_ij, it follows that p'_ij = 1 − p'_ji. The log evidence vanishes for either outcome. The control can still forecast which image match will improve. It demonstrates that sign accuracy alone is insufficient to infer location.

Average the four log ratios to obtain antisymmetric pair evidence R_ij. Let U be baseline station logits and π their softmax. Use z_i = U_i + w Σ_j π_j R_ij. This [weighted projection](../neighborhoods/methods.md) avoids treating correlated rival comparisons as independent observations. It is a composite score. It does not assume a joint probability distribution over all pair outcomes.

The symmetric control uses the same transformation. The constant model uses calibration prevalence in both orientations. Raw gain uses g_i − g_j. The gate multiplies this difference by the indicator that the symmetric probability exceeds one half. The reverse control flips d and retains the full model multiplier. Select each multiplier by full-list log loss from calibration-region predictions made without that region, using the chosen penalties. Zero is allowed. The full model selected 2. The same calibration regions serve both hyperparameter searches. Their tuning losses are not independent test estimates.

## Reporting and checks

Use six other simulated regions and masked Apollo 15, 16 and 17. The forecast analysis orients each pair with the labeled station first, averaging non-tied folds and rivals within each query. Labels play no part in scoring a station list. The strongest rival is the highest baseline logit excluding the true station. The full-list analysis compares all candidates without that restriction. Primary tables weight queries equally. Descriptive intervals average queries within station and resample stations within region 20,000 times (seed 63927). This does not establish population-level generalization across missions.

From counterfactual/ run `python -B counter.py`, `python -B audit.py` and `python -B diagnostic.py` with NumPy. The replay uses existing checked-in archives and needs no GPU. To reproduce fitting run `python -B counter.py train` in a separate copy without freeze.sha256. The audit verifies the input manifest, baseline and raw-gain replay, feature ordering, sign-ratio identities, suppression of held-out scores during forecasting and permutation of candidate indices. The NPZ files store station logits per model and region. The pair CSV files store sign forecasts for both candidate identities, gain differences and log ratios.
