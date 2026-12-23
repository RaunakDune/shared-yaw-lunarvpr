# When is another view worth taking?

**With six photographs, finite-horizon planning identified 34 of 52 masked Apollo panoramas. Greedy selection and farthest spacing each identified 41.** Planning ahead helped allocate travel in matched simulations. A discrepancy between the map and the observation surface could erase that benefit.

[Protocol](plan.md) | [Freeze before evaluation](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/42d27e3) | [Calibration](config.json) | [Image decisions](images.csv) | [Summary](summary.csv)

## Masked Apollo replay

The task is station identification within a known mission. The 1,184 photographs form 52 known sweeps at 31 stations. All methods start with the first two frames. The candidate pool consists of the next eight indices selected by repeatedly maximizing circular index distance from those already in the pool or acquired. No photograph outside the chosen budget supplies image evidence. Index spacing only approximates angular coverage.

| Six frames | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Log loss, bits | Brier | Held-out simulation /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive horizon | 9 | 8 | 17 | 34 | 1.609 | 0.492 | 35 |
| Fixed batch | 11 | 7 | 18 | 36 | 1.316 | 0.418 | 38 |
| Greedy success | 12 | 11 | 18 | 41 | 1.190 | 0.367 | 39 |
| Farthest spacing | 11 | 12 | 18 | 41 | 1.152 | 0.357 | 39 |

Against spacing, adaptive selection corrected one decision and lost eight. The paired difference was -13.5 percentage points with a 95% percentile interval of -25.0 to -2.1 points from 20,000 station-cluster resamples stratified by mission. Against the batch it won four and lost six, with interval -15.7 to +7.8 points. These intervals describe variation within three previously studied missions.

| Separate acquisition budgets | 4 frames | 6 frames | 8 frames |
|---|---:|---:|---:|
| Adaptive horizon | 36 | 34 | 41 |
| Fixed batch | 35 | 36 | 38 |
| Greedy success | 37 | 41 | 41 |
| Farthest spacing | 34 | 41 | 37 |

Each budget starts a new plan. The four-frame adaptive choices need not be a prefix of the six-frame choices. The six-frame comparison was primary.

### Why the predicted benefit did not transfer

After two frames, the model predicted mean terminal success of 73.4% with adaptive choices and 69.2% with a fixed batch. Actual scores were 65.4% and 69.2%. The adaptive and batch sets differed on 51/52 panoramas. The held-out simulation images also reversed the predicted ordering. This points to a mismatch already present before transfer to Apollo.

The planner predicts two terrain contrast signs per future frame. The [masked decoder](../active/README.md) updates from continuous skyline and boundary scores. The signs share a latent sweep phase and direction, but the model assumes independent noise conditional on those variables and station. The real sequence can have irregular spacing, cumulative registration errors and shared occlusions. Exact optimization of this proxy does not imply optimal choices for the image decoder. These results do not isolate which approximation caused the reversal.

## Experimental design

We reused the simulation-calibrated station decoder and the [fiducial-masked inputs](../marginal/methods.md). On training image blocks 0, 2, 4 and 6, the best of nine logistic scales was 0.25 by six-frame station log loss. Blocks 1, 3, 5 and 7 and all Apollo labels were excluded from fitting. The planning signatures retain the quadratic and cubic contrast signs from the earlier four-bit model after removing constant and linear terms. Each signature has four possibilities. The calibration scale applies to projected image-planning contrasts. Prior studies inspected these missions.

Write b(s,h) for the joint belief over station and sweep phase including direction. For a remaining pool A and r acquisitions, let U be the unnormalized joint mass after hypothetical readings. Use the recursion

    V(0,U,A) = max_s sum_h U(s,h)
    V(r,U,A) = max_{a in A} sum_z V(r-1,U Q(z|s,h,a),A excluding a).

Because the mass includes the likelihood of the branch, summing already weights the outcomes correctly. Maximization at each internal node allows a later decision to depend on the previous reading. The implementation caches subsets in sorted frame order and contracts the common phase only at the leaves. It searches the full remaining horizon inside the shortlist at every step. After acquiring a real frame we recompute the belief from all acquired evidence. The fixed batch chooses the best subset before future outcomes are known. Greedy uses r = 1 at every step. Both optimize predicted probability of correct recognition. Spacing takes the first available shortlist indices.

## Three-look route experiment

These are **simulated sensor readings**, including on Apollo terrain. No controlled walks can be recovered from the archive. The compass experiment has a uniform station prior, twelve equally likely first headings and a two-bit sensor. It uses the earlier [simulation noise calibration](../observability/README.md), with logistic noise matched to a 2 degree standard deviation. The changed signature and third look prevent direct comparison with the previous four-bit, two-look study.

Start at the center. For the next two looks the observer can rotate or use one 15 m cardinal move. Once moved, the observer must stay at that destination. No route repeats a position-heading pair. All policies cap commanded travel at 15 m on every path. The limited policy also caps nominal expected commanded distance at 3 m per region. The latter is an assumed resource budget.

| Policy | Six held-out maps, accuracy | Mean command | Apollo maps, accuracy | Mean command |
|---|---:|---:|---:|---:|
| Optimal stationary | 21.10% | 0 m | 38.98% | 0 m |
| Greedy, one move available | 21.80% | 14.95 m | 39.48% | 15.00 m |
| Adaptive, one move available | 22.55% | 14.60 m | 40.84% | 14.85 m |
| Adaptive, additional mean constraint | 21.65% | 3.00 m | 39.89% | 3.00 m |

On matched Apollo maps the limited policy commanded a move before the second look in 0.97% of trials and before the last in 19.04%. About 95% of its moves occurred at the last opportunity. It gained 0.91 percentage points over staying put and slightly exceeded greedy accuracy while using one fifth as much expected travel.

### Optimality and budget checks

For a price c per move, backward induction maximizes terminal success minus c times move probability. The state includes current position and remaining permission to move. The initial heading is exogenous. We enumerate all outcomes and use 44 bisection steps to find adjacent optimal policies around move probability 0.2. Randomizing once between these policies attains the budget in expectation. Each constituent respects the path cap.

For any nonnegative c, the best priced value plus 0.2 c upper bounds the constrained success probability. Recomputing the price from the two mixture endpoints and solving again gives a gap below 1e-9 for all nine matched regions. The [certificates](certificates.csv) are conditional on the finite action space and specified observation law.

### Sensitivity on Apollo maps

| Observation law | Stationary | Adaptive | Mean constrained | Constrained mean executed distance |
|---|---:|---:|---:|---:|
| Matched | 38.98% | 40.84% | 39.89% | 3.00 m |
| 40 m terrain spacing | 38.53% | 36.99% | 38.06% | 2.94 m |
| 60 m executed per move | 38.98% | 35.26% | 38.07% | 12.00 m |
| Double noise | 24.66% | 25.54% | 25.10% | 3.08 m |
| Combined mismatch | 29.32% | 27.82% | 29.01% | 11.97 m |

Policies and decoder stay fixed while true branch probabilities change. The combined stress uses 80 m terrain, 60 m actual displacement and 1.5 times noise. Doubled noise alone exceeded the mean target slightly. A command cap cannot enforce executed distance under displacement error. See [per-region outcomes](routes.csv) and [region averages](travel_summary.csv).

## Reproduction

Run `python study.py` and then `python audit.py` here with NumPy and one BLAS thread. The audit checks frozen hashes, repeats the calibration, compares the recursion with exhaustive search on a small independent example, masks unselected evidence in all 100 primary adaptive decisions and checks the route bounds. The experiment requires no GPU.
