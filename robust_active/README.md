# Robust active lunar localization

**Six selected frames identified 41 of 52 fiducial-masked Apollo panoramas, tying farthest spacing.** The earlier information-gain policy identified 35. Adding a cost for walking reduced travel in simulation but failed to hold it to the training target. For the two-look compass experiment, turning in place remains a strong choice.

[Protocol](plan.md) | [Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/b9d28d4) | [Calibration](config.json) | [All selections](views.csv) | [Aggregate scores](summary.csv)

## Observed Apollo performance

Every policy starts with the first two frames in film order, uses the same independent station decoder and knows the sequence length and mission. We reuse [masked observations](../marginal/methods.md) from 1,184 photographs at 31 stations. Previous studies have examined these groups. The new policies used simulation alone for fitting.

| Six-frame selection | Hits /52 | Log loss (bits) | Brier | Largest gap |
|---|---:|---:|---:|---:|
| Original information gain | 35 | 1.601 | 0.508 | 41.7% |
| Worst-case gain | 41 | 1.227 | 0.365 | 44.0% |
| Original gain + coverage | 38 | 1.263 | 0.402 | 24.9% |
| Worst-case gain + coverage | 41 | 1.139 | 0.366 | 25.0% |
| Farthest spacing | 41 | 1.152 | 0.357 | 25.1% |

The last column averages the widest gap between selected frame indices as a fraction of the circular sequence. Actual photograph angles vary. The combined policy and spacing disagreed on correctness eight times, four wins each. The 95% percentile interval for the accuracy difference was -8.1 to +9.8 percentage points from 20,000 station-cluster resamples within missions. Log loss slightly favored the combined policy and Brier slightly favored spacing.

| Six-frame policy | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Held-out simulation /48 |
|---|---:|---:|---:|---:|
| Combined | 12 | 10 | 19 | 43 |
| Farthest spacing | 11 | 12 | 18 | 39 |

At four frames the combined policy scored 37 versus 34 for spacing. At eight it scored 38 versus 37. Extra evidence sometimes reversed correct decisions. The robust term alone reached 41 at six frames, so the coverage term has no demonstrated incremental accuracy benefit on Apollo at the primary budget.

## How the policy works

For station probabilities p and action a, each model predicts a distribution Q over the 16 four-bit horizon signatures defined in [the original study](../active/README.md). For each model compute

    I(a) = H(sum_s p_s Q(s,a)) - sum_s p_s H(Q(s,a))
    R(a) = minimum I(a) across the specified models
    U(a) = R(a) + lambda max_b R(b) C(a) - cost * 1[move].

H is entropy in bits. C is angular distance to the nearest selected view divided by the largest such distance among candidates. The image code divides the first two terms by the largest gain before ranking. The minimum covers a finite set of plausible channels. It gives no guarantee against arbitrary mismatch or decoder errors.

For image replay, the station posterior stays fixed across planning models. The nominal channel uses the original heading and sweep-direction posterior. Three alternatives smooth terrain over five bins, mix in 20% uniform signature noise and vary sweep speed by factors 0.8, 1 and 1.2, recomputing phase weights. Nominal spacing is the smaller of 24 degrees and 360 degrees divided by sequence length. Selected frames alone contribute evidence.

On even image blocks 0, 2, 4 and 6, minimize mean station log loss at 4, 6 and 8 frames. Weights 8 and 16 tied at 0.874 bits and the smaller won. Odd blocks test transfer. Image replay has no displacement charge since all actions select another photograph in the same panorama.

## Controlled movement experiments

These are **simulated observations**, including the rows using Apollo topography. A compass-equipped observer takes two looks. The first has uniform heading and station. The next has twelve possible headings and five positions including the current position and four 15 m cardinal moves. Exclude an exact repeat. Enumerate both 16-outcome signatures to compute expected accuracy, log loss and command rate. No archived photograph supplies the outcome of a commanded walk.

The four planning models use native terrain, a 40 m local surface, a 60 m executed displacement instead of 15 m, or doubled sensor noise. Each model updates its station belief from the first signature. The final decoder always uses the native model. The additional stress case combines an 80 m local surface, 60 m execution and 1.5 times noise. This combination is outside the planning set.

We assumed a 20% average move allowance per training scenario. We selected the charge minimizing worst scenario mean log loss among feasible charges across six training regions. The selected 0.006 bits per commanded move gave a maximum scenario mean of 16.9% for cost-aware robust gain without coverage. This is a preference in the decision rule, with no conversion to joules or physical risk.

| Matched terrain | Six held-out regions, accuracy | Move rate | Apollo maps, accuracy | Move rate |
|---|---:|---:|---:|---:|
| Turn in place, nominal gain | 18.42% | 0% | 32.86% | 0% |
| Nominal gain, free travel | 18.99% | 96.4% | 33.74% | 98.8% |
| Robust gain, free travel | 18.69% | 93.7% | 32.79% | 97.8% |
| Robust gain + cost | 18.52% | 27.4% | 32.84% | 63.1% |
| Robust gain + coverage + cost | 16.49% | 23.2% | 27.78% | 35.9% |

The full policy transfers the image weight unchanged. With only one initial bearing, turning 180 degrees scores 1 on coverage and every other choice scores at most 5/6. At weight 8 the coverage advantage exceeds the entire normalized gain range. A stationary opposite view is always available at zero charge. Thus the combined policy effectively fixes the second heading opposite the first, leaving only position selection. This explains why the image weight is a poor default for two-look planning.

On Apollo maps under combined mismatch, rotation alone scored 25.14%, robust gain plus cost 24.34%, and the full policy 20.88%. See [region means](motion_summary.csv) (group 2 denotes the six held-out regions and 15 the three Apollo maps) and [all charge settings](movement.csv).

**Forecast conditioned on masked frames.** After six selected frames, the combined rule recommended a 15 m move for 5/52 panoramas. This forecast averages nearest-bearing distance over inferred sweep phase, uses the image posterior and assumes a compass for the next action. It differs from the two-look experiment in history, coverage and belief. The [recommendations](forecasts.csv) have no measured follow-up. The net column subtracts the charge from worst-case information alone.

## Exploratory budget controls

After seeing the travel overrun, we tested two expected-budget rules without altering the frozen results. Both use robust gain without coverage. Ranking first-look outcomes by the advantage of walking and allocating up to 20% nominal probability mass gave 32.69% accuracy at 20% moves on matched Apollo maps. Under doubled noise that rate rose to 21.02%. Independently permitting a beneficial move with probability 0.2 bounds the expected rate under any history distribution. It gave 32.52% accuracy at 19.55% moves on matched Apollo maps. Neither control limits actual moves in every finite run. See [budget results](budget.csv).

## Reproduction

Run `python study.py`, `python audit.py` and `python budget.py` from this directory using NumPy with one BLAS thread. The audit checks the input hashes, repeats calibration and verifies all 100 six-frame combined selections with unselected frame evidence replaced by missing values. [Paired results](paired.csv) record correctness changes relative to spacing and whether the selected set matched nominal gain plus coverage.
