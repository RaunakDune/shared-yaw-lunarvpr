# Predicting the decoder's next observation

**At the primary six-frame budget, replanning with predicted decoder scores identified 37 of 52 Apollo panoramas.** The previous finite-horizon planner identified 34 and simple spacing identified 41. At eight frames, replanning and one-step selection both reached 43. The results give little reason to pay for repeated subset searches at these budgets.

[Protocol](plan.md) | [Freeze before replay](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/ca47940) | [Fit](config.json) | [Decisions](images.csv) | [All scores](summary.csv) | [Paired comparisons](paired.csv)

## Frozen photograph replay

Each decision identifies a station within a known mission. We reuse 1,184 fiducial-masked photographs grouped into 52 sweeps at 31 stations. These missions have appeared in prior analyses. All new fitting used simulation alone. Starting with frames 0 and 1, each policy has the same eight further candidates shortlisted by farthest circular index spacing. Only selected images supply evidence to the decoder.

| Six frames | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Loss, bits | Brier | Held-out simulation /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decoder loss, replan | 11 | 9 | 17 | 37 | 1.335 | 0.418 | 38 |
| Decoder accuracy, replan | 11 | 7 | 16 | 34 | 1.547 | 0.478 | 37 |
| Decoder loss, fixed batch | 12 | 10 | 18 | 40 | 1.211 | 0.366 | 38 |
| Decoder loss, one step | 11 | 9 | 18 | 38 | 1.359 | 0.415 | 38 |
| Replan without terrain features | 10 | 9 | 19 | 38 | 1.327 | 0.402 | 36 |
| Previous adaptive horizon | 9 | 8 | 17 | 34 | 1.609 | 0.492 | 35 |
| Previous greedy success | 12 | 11 | 18 | 41 | 1.190 | 0.367 | 39 |
| Farthest spacing | 11 | 12 | 18 | 41 | 1.152 | 0.357 | 39 |

Replanning corrected eight previous adaptive errors and introduced five. The paired accuracy difference was +5.8 percentage points with a 95% percentile interval from -8.2 to +20.4. Against spacing, four wins and eight losses gave -7.7 points with interval -20.4 to +4.1. Both intervals include zero. We resampled stations within missions 20,000 times, keeping each station's photographs together. Results weight panoramas equally.

| Separate plans by total frame count | 4 | 6 | 8 |
|---|---:|---:|---:|
| Decoder loss, replan | 37 | 37 | 43 |
| Fixed batch | 35 | 40 | 42 |
| One step | 37 | 38 | 43 |
| Previous adaptive horizon | 36 | 34 | 41 |
| Farthest spacing | 34 | 41 | 37 |

Each budget starts a new plan. The eight-frame result is secondary. The earlier policies use the archived [finite-horizon comparison](../horizon_design/README.md). The decoder and shortlist are shared. Both the observation model and planning algorithm changed from the earlier adaptive method.

## Can the model predict which photograph helps?

After the same two starting frames, forecast the true-station log loss for every possible next photograph, including those outside the shortlist. Score each forecast against the actual update. Average within each sweep first. The 1,080 Apollo opportunities share only 52 starting histories. Squared error evaluates the predicted centered evidence vector conditional on the true source station. Frame choice integrates over all station hypotheses.

| Apollo forecast | Evidence MSE | Mean within-sweep correlation | Realized loss at forecast minimum |
|---|---:|---:|---:|
| History and spacing | 4.171 | 0.066 | 1.850 bits |
| History, spacing and terrain | 3.614 | 0.092 | 1.821 bits |

Terrain reduced conditional score MSE by 13.4%. The planner's selected view saved 0.111 bits relative to a uniformly random next frame (1.932 bits). Retrospectively selecting the best realized view using labels gives 0.548 bits. The model captured about 8% of this gap. Its average predicted loss across all actions was 1.408 bits, so it was also optimistic. On 480 held-out simulated opportunities the correlation was 0.025 and selected loss was 1.867 bits versus 1.849 for uniform choice. Weak ranking already appears in simulation.

In a [post hoc check](revealed.csv), we supplied the correct station only to the forecast mixture, keeping the actual decoder unchanged. Apollo selected loss fell to 1.564 bits, while correlation remained 0.093. Uncertain starting beliefs affect the chosen minimum. Even a correct source identity left most of the opportunity to rank photographs unrealized. No labeled forecast was used in the policy.

[Per-frame predictions](predictions.csv) | [Per-sweep diagnostics](diagnostic.csv)

## Model and decision rule

Let e(i) be the centered contribution of photograph i across stations. The [independent masked decoder](../active/README.md) adds twice the skyline score and eight times the boundary score for each of three pose peaks, reduces over peaks by log-sum-exp, multiplies by 0.5 and subtracts the station mean. For a selected set A, the station probabilities are

    p(A) = softmax(sum_{i in A} e(i) / sqrt(|A|)).

We predict e rather than a fixed change to the normalized logits. Every hypothetical acquisition also changes the scale of the existing evidence.

For each hypothesized true station s, predict a vector of mean future contributions by ridge regression. The history model uses source identity relative to each scored candidate, angular proximity, past scores and nearby scores. The full model adds terrain contrasts from 50 degree windows, best alignment residuals against each candidate, elevation and shape strength. It averages over the earlier decoder's conditional sweep phase and direction. No candidate photograph is read to construct its own forecast.

Fit on simulated blocks 0, 2, 4 and 6 with 12 panoramas each. For each panorama use the two-frame start and twelve additional sampled histories. Select ridge penalties by leave-one-block-out mean squared error, 0.1 for the full model and 0.01 for history. Test on odd blocks and Apollo. Whole residual trajectories from the 48 held-out training predictions at the initial history provide a fixed empirical distribution. Align the true source coordinate, permute competitors, shift eight angular slots and recenter the residuals. This preserves some cross-frame dependence. It assumes transferable residual structure, approximate angular spacing and exchangeable competitor errors. The residual distribution does not update with history length.

For every remaining subset B filling the budget, evaluate the terminal decoder on each source and residual trajectory. The primary risk is

    R(B) = sum_s p_s(A) mean_r [-log2 p_s(A plus simulated B | s,r)].

Choose the lowest-risk subset. Acquire its lowest one-step risk member, update from the real decoder and solve again. This is receding-horizon batch optimization. Future observations within each hypothetical batch cannot change that batch. The fixed policy commits to the initial subset, the one-step policy searches singletons, and the accuracy policy maximizes simulated top-one success with loss as tiebreak. The empirical forecast uses decoder beliefs as Bayesian weights. It does not guarantee a calibrated generative posterior.

## Verification

Run `python design.py`, `python audit.py` and `python diagnose.py` here with NumPy and one BLAS thread. The audit repeats simulation fitting, verifies input hashes, compares vectorized risk with direct posterior enumeration, recomputes the 1,500 new decisions from individual evidence contributions and repeats all 100 primary decisions with unselected rows replaced by missing values. No movement or new camera captures are claimed.
