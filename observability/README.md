# How much does a lunar horizon reveal about location?

**Five of six errors from the masked pivot estimator involved station pairs in the most ambiguous quarter of their mission.** Four also fell in the closest quarter by distance. The clearest example is Apollo 15. Two panoramas were assigned to the same wrong station 80 m away. In our simulated observation model, even a complete horizon with heading and local displacement supplied has a 40.5% minimum error for this pair.

This study measures closed-set station recognition within a known mission. The limits apply only to the stated skyline measurements. Full camera imagery, relative motion and other sensors can carry additional information. The 52 panoramas have appeared in previous studies. We [froze the protocol and code](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/4a1f24c) before the new evaluation and used simulation alone for calibration.

## Fiducial-masked Apollo evaluation

We reran the pivot estimator on centered, contiguous fractions of each panorama and checked the full scores against the archive. The 1,184 photographs cover 31 stations. Counts give each panorama one vote. The last three columns give each station equal weight within its mission, then average the three missions.

| Input | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Correct /52 | Balanced accuracy | Confidence | Gain over uniform, bits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pivot, 25% | 2 | 6 | 16 | 24 | 42.3% | 69.5% | 0.51 |
| Pivot, 50% | 8 | 12 | 16 | 36 | 71.0% | 76.1% | 1.44 |
| Pivot, 75% | 9 | 14 | 19 | 42 | 82.8% | 85.1% | 2.40 |
| Pivot, full | 11 | 15 | 20 | **46** | 89.8% | 91.2% | 2.51 |
| Reconstructed horizon, native map | 0 | 1 | 5 | 6 | 10.6% | 94.4% | −77.41 |

The pivot benefited most from additional frames on Apollo 15 and 16. Frame fractions do not correspond to fixed angles. The crops reuse track identities built on full sequences. No cross-panorama pose graph was used.

**The Gaussian decoder transferred poorly.** Across native, 10, 20, 40 and 80 m local maps it scored 6, 7, 7, 9 and 9. The extreme negative log score measures the penalty for assigning tiny probabilities to true stations. It does not measure negative mutual information.

In a [post hoc check](residuals.csv) we supplied the true station and searched all 360 heading and displacement combinations for the smallest median absolute residual after removing a fitted constant. The median signed offset was +9.71°, +8.24° and +4.78° by mission, +7.74° pooled, versus −0.003° in held-out simulation. Even after removing the offset, the median shape error was 2.03° on Apollo versus 0.16° in simulation. A camera-derived vertical reference can drift from physical horizontal. These residuals also include map, registration and skyline errors. This diagnostic changed no predictions.

## Information available under the assumed measurement model

We generated observations using each mission's terrain and station list, with uniform station prior, uncertain heading, position, tilt and elevation. The simulation-selected effective noise was 2° per 5° bin. These measurements use a physical vertical reference. The following estimates describe **simulated observations at Apollo sites**.

| Mission | Stations | Prior bits | Information at 240° | Bayes error at 240° | Conservative Fano floor at 240° | Bayes error at 360° |
|---|---:|---:|---:|---:|---:|---:|
| 15 | 9 | 3.17 | 2.448 ± 0.007 | 24.5% | 8.4% | 15.7% |
| 16 | 11 | 3.46 | 2.271 ± 0.008 | 33.4% | 15.4% | 19.8% |
| 17 | 11 | 3.46 | 3.054 ± 0.004 | 13.1% | 3.7% | 8.8% |

Uncertainty is one Monte Carlo standard error. The Fano column gives a pointwise one-sided 95% lower bound conditional on the model. Each primary arc uses 512 draws per station. See [derivation and assumptions](methods.md).

| Arc | 30° | 60° | 120° | 180° | 240° | 360° |
|---|---:|---:|---:|---:|---:|---:|
| Mean station information, bits | 0.31 | 0.73 | 1.63 | 2.22 | 2.59 | 2.91 |
| Mean Bayes error | 80.4% | 70.1% | 48.2% | 33.4% | 23.7% | 14.8% |

At 240°, coarsening the inner 800 m to 80 m spacing increased mean error to 25.8%. Raising tilt SD from 0.5° to 2° raised it to 27.8%. Changing the displacement alternatives from 15 to 60 m gave 24.1%. Halving or doubling noise gave 10.9% and 41.5%. The inferred limit depends strongly on measurement quality. Four Apollo 15 windows have incomplete high-resolution coverage.

## Which errors look geographically ambiguous?

Rank 1 denotes the largest modeled binary error among all pairs at 240°. The last column gives the best possible error with heading and displacement revealed. Station indices start at zero.

| Mission | True → chosen | Misses | Separation | Ambiguity rank | Binary error | With heading and displacement |
|---|---|---:|---:|---:|---:|---:|
| 15 | 7 → 8 | 2 | 80 m | 1/36 | 44.2% | 42.6% |
| 15 | 1 → 6 | 1 | 245 m | 2/36 | 27.0% | 22.9% |
| 16 | 0 → 6 | 1 | 2,517 m | 12/55 | 6.7% | 1.8% |
| 17 | 9 → 10 | 1 | 196 m | 1/55 | 40.6% | 39.7% |
| 17 | 6 → 4 | 1 | 4,112 m | 31/55 | <0.01% | <0.01% |

The Apollo 17 long-range miss is a counterexample to an explanation based entirely on terrain ambiguity. Rare errors have high relative Monte Carlo uncertainty. The five distinct confused pairs give little leverage to establish an advantage over distance alone. The distance comparison was added after evaluation.

## Independent simulation regions

On 144 held-out queries from six non-Apollo terrain patches, the frozen Gaussian decoder recovered 73/144 versus 75/144 with the earlier robust skyline matcher. It improved log score gain from 1.27 to 1.62 bits and reduced Brier score from 0.613 to 0.572. Mean modeled information was 1.61 bits at 240°. With identical twelve-station layouts up to rotation, modeled error ranged from 5.2% at ARISTARCH10 to 84.9% at BERESHEET1. The terrain under a fixed sampling design matters substantially.

A useful next experiment would pair the pivot estimator with independently measured gravity and test local parallax or near-field landmarks specifically on the 80 m and 196 m pairs. More accurate heading alone leaves both difficult in this channel.

## Reproduction

From this directory run `python evaluate.py`, `python audit.py` and `python residuals.py` with NumPy and one BLAS thread. The audit repeats calibration and verifies frozen inputs. The included terrain banks avoid a fresh DEM download. To rebuild them on the original archive host, run `../observability/terrain_bank.py` from dense/ with integer region IDs 0 through 11 and 15 through 17 as separate arguments. This requires the project's source windows, Apollo terrain archive, SciPy, OpenCV and Rasterio.

[Protocol](plan.md) · [Calibration](config.json) · [Metrics](metrics.csv) · [Predictions](predictions.csv) · [Channel estimates](limits.csv) · [Pair estimates](pairs.csv) · [Errors](misses.csv)
