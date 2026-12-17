# Does modelling neighbouring errors and occlusion improve lunar retrieval?

**Only the visibility ablation improved both accuracy and confidence on all three missions.** The primary model combined spatial dependence with a hidden visibility state. It improved pooled accuracy slightly, but predicted probabilities transferred poorly. The visibility result is promising relative to the matched independent-error baseline. Its one-hit difference from the earlier joint solver gives no evidence of superiority over that solver.

We [froze all four models](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/6c356ed) before the photo run. The [evaluation plan](plan.md) names the combined model as primary. Each temperature was learned exclusively from simulated views. Earlier studies had already examined the Apollo imagery. The inherited pose prior, film rectification, map bank and contour extractor are unchanged. This is a frozen re-evaluation of a familiar benchmark.

## Frozen Apollo results

The independent variant reproduces every prediction of the [previous uncertainty model](../uncertainty/README.md). Its temperature was refitted on the same new synthetic calibration sample as the other models. Lower negative log likelihood (NLL, in nats), multiclass Brier score and ten-bin expected calibration error (ECE) are better.

| Model | Apollo 15 /261 | Apollo 16 /348 | Apollo 17 /575 | Pooled /1,184 | NLL | Brier | ECE | Correct above 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent | 109 | 94 | 285 | 488 | 1.731 | 0.677 | 7.20% | 181/192 |
| Spatial only | 87 | 101 | 294 | 482 | 1.982 | 0.715 | 13.14% | 242/285 |
| Visibility only | 112 | 102 | 292 | 506 | 1.693 | 0.667 | 5.95% | 175/186 |
| **Spatial + visibility** | **94** | **105** | **296** | **495** | **1.831** | **0.693** | **9.85%** | **213/236** |

The combined model gained 69 matches and lost 62. Its NLL improved only on Apollo 16. The paired station sign-flip p-values for accuracy were 0.500, 0.176 and 0.266. Apollo 15 lost 15 hits and accounts for most of the calibration degradation. A fixed dependence strength fits some regions more closely than others in simulation. We have no independent pixel-level occlusion labels for these photographs.

| Mission | NLL, independent → visibility → combined | ECE, independent → visibility → combined |
|---|---|---|
| Apollo 15 | 1.627 → 1.589 → 1.891 | 13.54% → 13.41% → 20.05% |
| Apollo 16 | 2.050 → 2.032 → 2.009 | 8.18% → 5.63% → 7.29% |
| Apollo 17 | 1.586 → 1.534 → 1.696 | 7.90% → 6.58% → 10.62% |

The visibility-only variant recovered 28 matches and lost ten. Its higher accuracy and lower NLL coexist with lower coverage at 90% confidence. Its accepted accuracy was 94.1% versus 94.3% for the independent baseline. Relative to the earlier 505-hit [joint terrain solver](../TerrainPose/README.md), it gained 74 and lost 73.

### Uncertainty in the comparisons

After evaluation we resampled stations with replacement within each mission 20,000 times, retaining all frames at each sampled station. These are exploratory percentile intervals conditional on three missions. They exclude uncertainty in calibration fits and model selection and have no multiplicity adjustment.

| Change vs independent | Accuracy, percentage points (95% interval) | NLL change (95% interval) |
|---|---:|---:|
| Combined | +0.59 [−2.30, +3.28] | +0.100 [+0.011, +0.196] |
| Visibility only | +1.52 [+0.39, +2.68] | −0.039 [−0.060, −0.018] |

Against the earlier 505-hit solver, the visibility-only accuracy change was +0.08 points [−2.27, +2.80]. Treat the visibility finding as a candidate for replication on new missions.

## What simulation taught the models

We reused the six [terrain blocks](../perspective/README.md), each with 12 randomly sampled sites, and generated three new orientations per site. Each observer was displaced by a Gaussian 30 m per horizontal axis. Headings are uniform on the circle, pitches uniform between −22° and +6°, and rolls uniform between −18° and +18°. Each pose generated four paired masks. The same query geometry appears in all four conditions, so 864 examples represent 216 distinct poses. The candidate list contains the 12 sites in that region.

- Smooth errors perturb the query's angular horizon with Gaussian-smoothed noise, using a 1° to 6° kernel SD and 0.04° to 0.6° amplitude SD. The reference map stays unchanged.
- Occlusion raises part of the visible contour by up to 12–100 pixels with a rounded or boxy foreground silhouette. The same obstruction is applied to the clean and perturbed images before contour extraction.
- These are synthetic silhouettes. They omit illumination, texture, film artifacts and many real foreground shapes. Both query and reference use the same underlying elevation product. The perturbations represent errors in predicted horizon angles rather than a measured 3D elevation covariance.

The calibration blocks were Imbrium, northern farside and north polar. Tranquillitatis, southern farside and south polar were reserved from temperature fitting. We minimized log loss separately for each model on 432 calibration examples. The fitted temperatures were 5.325, 2.696, 5.582 and 3.431 in table order. The frozen scores are divided by temperature before softmax. No temperature affects the top station.

| Held-out synthetic condition, 108 each | Independent | Spatial only | Visibility only | Combined |
|---|---:|---:|---:|---:|
| Clean | 75 | 74 | 75 | 74 |
| Obstructed | 55 | 46 | 67 | 62 |
| Smooth error | 39 | 49 | 37 | 49 |
| Both | 31 | 35 | 32 | 38 |
| Total | 200 | 204 | 211 | 223 |
| NLL | 1.738 | 1.656 | 1.682 | 1.572 |
| ECE | 9.53% | 5.48% | 7.88% | 5.56% |

On simulated combined errors the joint model gained seven hits. In real images the same model transferred less reliably. On the pooled synthetic holdout, 121/122 predictions above 90% confidence were correct. On Apollo that number fell to 213/236.

### Separating calibration effects

The previous simulation temperature of 2.912 gave the independent baseline 18.31% Apollo ECE. The new synthetic conditions alone reduced that to 7.20% without changing a single station prediction. Credit the visibility model only for the subsequent change to 5.95%.

An exploratory check applied the independent temperature of 5.325 to every variant. The combined model then reached NLL 1.695, ECE 2.59% and Brier 0.678, with 114/120 correct above 90%. This temperature was chosen after comparing results, although its value came from simulation. This sensitivity suggests the transfer of probability scale deserves separate study. It does not replace the frozen primary result.

## Observation model

Use the same pose and observer-position integral as in the [uncertainty experiment](../uncertainty/README.md). For an active ray let $q_i=\sqrt{w_i}(H_i-e_i)$, where $H_i$ is predicted elevation and $e_i$ is the elevation of the rotated image ray. Let $f_s$ denote a Student-t density with two degrees of freedom and scale $s$. The independent model uses $f_s(q_i)$.

For consecutive visible samples the spatial model uses

$$
f_{s\sqrt{1-\rho^2}}(q_i-\rho q_{i-1}),\qquad \rho=0.75.
$$

This autoregressive coefficient defines conditional dependence. The Student-t innovations have infinite variance, so the coefficient should not be read as an empirical Pearson correlation. The first valid sample after a gap uses $f_s(q_i)$. The scale factor is a modelling choice. We omit only constants shared across station hypotheses, including the confidence Jacobian.

The hidden state is visible or obstructed. The transition matrix in that order is

$$
P=\begin{pmatrix}0.95&0.05\\0.25&0.75\end{pmatrix}.
$$

We start at its stationary distribution $(5/6,1/6)$. An obstructed ray has broad density $f_4(q_i+2\sqrt{w_i})$, favouring contours above the true horizon. This still weakly depends on predicted terrain. Missing rays carry unit likelihood. Each adjacent pair of visible states uses the autoregressive density in the combined model. All other entries into visibility reset the residual. Multiplying the 32 transition-emission matrices sums over the hidden paths. The GPU uses normalized parallel matrix products. The implementation treats visibility as latent and supplies no obstruction masks to the matcher.

All variants share the original independent-error proposal to isolate the likelihood. That proposal can miss new modes. With a coarser integration rule, 1,142/1,184 combined and 1,152/1,184 visibility decisions were unchanged. A serial float64 implementation reproduced three selected combined GPU log integrals to within 0.00004. This verifies arithmetic on those components, not convergence of the full posterior.

## Reproduction

From this directory run **python metrics.py**, **python check.py** and **python paired.py** with NumPy. The first verifies the frozen files and refits the synthetic temperatures in memory. All station ties, including abstentions, count as misses. Confidence metrics use uniform credit for ties. Above-threshold counts use a strict greater-than comparison.

To rebuild synthetic inputs, follow the [perspective data setup](../perspective/README.md) and run **python simulate_cases.py**. Use the [GPU environment](../uncertainty/README.md) for **python infer.py sim** and **python infer.py photo**. The kernel is assembled locally as pose.cu from the earlier source and visibility.cuh. The temperature file is already frozen. The fit command in metrics.py is for a fresh run before creating a freeze. Simulated arrays follow the condition order above. The final score channel order matches the four models in the tables.
