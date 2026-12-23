# Is the next lunar photograph worth a walk?

**With six photographs per panorama, selecting frames for expected station information identified 35/52 Apollo panoramas. Spreading the frames around the sweep identified 41/52.** A separate simulated experiment found that choosing where to look helped more than moving the observer. The archive supports replay of frame choices. It contains no controlled displacement trials.

[Protocol](plan.md) | [Freeze before evaluation](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/2c9c4ca) | [Simulation fit](config.json) | [Scores](summary.csv) | [Selections](decisions.csv)

## Masked photograph replay

Each of the 52 known panoramas starts with its first two frames in film order. All policies use the same station decoder within the known mission. The planner receives the sequence length and acquired frame evidence. It cannot inspect the next photograph before selecting it. The 1,184 source photographs cover 31 stations. Earlier studies used these missions. Calibration used simulation alone.

| Six frames | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Log loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Expected information gain | 9 | 9 | 17 | 35 | 1.601 | 0.508 |
| Farthest spacing | 11 | 12 | 18 | 41 | 1.152 | 0.357 |
| Film order | 11 | 5 | 17 | 33 | 1.583 | 0.487 |
| Random mean, 32 trials | 10.13 | 7.84 | 18.72 | 36.69 | 1.437 | 0.427 |

| Budget | Information gain | Farthest spacing | Film order | Random mean |
|---|---:|---:|---:|---:|
| 4 | 32 | 34 | 31 | 32.66 |
| 6 (primary) | 35 | 41 | 33 | 36.69 |
| 8 | 35 | 37 | 33 | 38.50 |

The same decoder scored 23/52 on the two starting frames and 42/52 using all frames. It scores photographs independently, so comparisons to earlier pivot or multi-station estimators would also change the decoder. Adding evidence can overturn correct decisions. The four held-out simulated image blocks showed a similar six-frame ordering, with 37/48 for information gain and 39/48 for spacing.

In an exploratory [paired analysis](paired.csv), information gain corrected six spacing errors and introduced twelve. The difference was -11.5 percentage points with a 95% percentile interval of -26.7 to +3.9 points from 20,000 station-cluster resamples within missions. The sample is too small to establish a general ranking. The largest unobserved gap between selected indices averaged 41.7% of the sequence for information gain and 25.1% for spacing. This suggests redundant coverage, although frame indices only approximate angle.

## What moving buys in simulation

We evaluated all possible outcomes of a two-look experiment under a specified four-bit horizon sensor. The first heading is uniform over twelve compass directions. For the second look the observer can turn, walk 15 m north, east, south or west and choose a heading, or optimize over both actions. Travel has zero cost. Results average regions equally. Both rows use simulated measurements.

| Terrain | Turn 180 degrees | Choose heading | Must walk | Choose either | Walk frequency |
|---|---:|---:|---:|---:|---:|
| Six held-out lunar regions | 16.17% | 18.42% | 18.99% | 18.99% | 96.4% |
| Three Apollo terrain maps | 27.41% | 32.86% | 33.74% | 33.74% | 98.8% |

On Apollo maps the second look contributed 0.255 bits for the opposite direction, 0.465 bits for optimized rotation and 0.490 bits for unrestricted choice. Most of the benefit came from turning. The planner had four times as many displaced positions as stationary ones. Frequent movement therefore says little about practical value.

With a 40 m observation surface and native planning maps, joint accuracy fell to 31.75% versus 32.23% for rotation. Executing 60 m when the planner assumed 15 m gave 31.15% versus 32.86%. This large displacement error is a stress test. In a post hoc [control](control.csv) excluding the initial bearing at every position, matched joint accuracy remained 33.72% versus 32.86% for rotation. See [all movement outcomes](motion.csv).

**Forecast from real images.** After six actively selected photographs, the mean predicted gain for a new compass-referenced view was 0.158 bits at the current position and 0.186 bits for the best 60 m move. Taking the better option per panorama added 0.032 bits on average, with movement favored in 47/52. These [forecasts](plans.csv) use the older 60 m proposal maps and the masked station posterior. No photograph was acquired at a commanded destination. The estimates assume compass access, feasibility and a common map alignment, and do not measure actual improvements.

## Method

For station posterior p and action a, let Q(s,a,z) be the probability of horizon signature z under station s. Score an action by

    I(S;Z | history,a) = H(sum_s p_s Q(s,a,:)) - sum_s p_s H(Q(s,a,:)).

Entropy uses base two. This targets station identity and integrates over heading before computing conditional entropy. For each 50 degree window, average into ten bins, remove constant and linear components and project onto four orthonormal polynomial contrasts of degrees 2 through 5. Each contrast contributes its sign after independent logistic noise. Enumerating all 16 signatures gives exact information gain for this proxy. A high predicted gain need not improve the actual image decoder.

**Archived frames.** Use [masked per-image proposals](../marginal/methods.md) with three skyline pose peaks per station. Each peak has score twice the sum of skyline score and four times boundary alignment. Log-sum-exp over peaks, sum across selected frames and divide by the square root of the frame count. Apply a simulation-fitted multiplier of 0.5 before softmax. The absolute heading prior has 36 phases and two sweep directions. Nominal steps are the smaller of 24 degrees and 360 degrees divided by sequence length, rounded cumulatively to 5 degree bins. For each station update phase weights from acquired peak probabilities using a wrapped 18 degree Gaussian kernel plus 0.01 floor. Ignore zero-evidence rows in that update. Average predicted signature probabilities over these weights and select the unobserved frame with maximum gain. Farthest spacing maximizes the minimum circular index distance to acquired frames.

Training used 48 simulated groups from even blocks 0 through 6. First fit temperature by mean station log loss on spread prefixes at 2, 4, 6 and 8 views. Then fit planning noise on active prefixes at 4, 6 and 8. The weak-signal optimum of 16 degrees is a ranking parameter for projected contrasts. This small calibration set and the approximate sweep model limit transfer. Test blocks 1, 3, 5 and 7 each have twelve groups.

**Compass simulation.** Use the separate [observability](../observability/README.md) simulation fit of 2 degrees per bin. Set logistic scale to twice the square root of three divided by pi to match that variance. Assume known heading and independent observations conditional on station and actions. Enumerate both signatures, all initial headings and uniform stations. The planner and decoder use the native likelihood throughout. The evaluation weights outcomes by the designated observation surface and executed displacement. The primary test excludes an exact repeat at the original site. A matched model is optimistic and the four-bit compression limits accuracy. The same physical scale is used for prospective compass forecasts.

## Reproduction

Run `python evaluate.py` then `python audit.py` here with NumPy and one BLAS thread. The audit repeats simulation calibration, verifies file hashes and the matched entropy identity, and repeats six-view decisions with every unselected frame replaced by missing values. No GPU is required.
