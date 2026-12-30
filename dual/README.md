# Independent distant and near-field lunar landmark matchers

Simulation calibration rejected every position update. The resulting system identified 42 of 52 masked Apollo panoramas, one fewer than the skyline baseline. Activating both experts on every panorama cost another correct decision. The strongest evidence against specialization came from simulation, where the near-field specialist retrieved fewer correct cells than a head trained on both ranges.

[Protocol](plan.md) | [Freeze before testing](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/69b7e0a) | [Predictions](predictions.csv) | [Summary](summary.csv) | [Paired differences](paired.csv)

## Station recognition

The task is to identify one candidate station per known panorama within a mission. We reused 1,184 fiducial-masked photographs grouped into 52 panoramas at 31 stations. These missions have informed earlier research decisions. This is a frozen comparison on a recurring benchmark. The photographs do not supply surveyed camera offsets for a metric position test.

| Model | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Skyline | 10 | 12 | 21 | 43 | 1.361 | .273 |
| Gated dual, identical here to distant only | 10 | 12 | 20 | 42 | 1.355 | .275 |
| Require positive agreement | 10 | 12 | 20 | 42 | 1.355 | .275 |
| Both experts always active | 10 | 11 | 20 | 41 | 1.364 | .278 |
| Single attitude without uncertainty | 10 | 12 | 20 | 42 | 1.358 | .276 |
| One pooled head, both stages | 10 | 12 | 20 | 42 | 1.381 | .276 |
| Shifted near correspondences | 10 | 12 | 20 | 42 | 1.364 | .277 |

The gated model corrected no skyline errors and lost one Apollo 17 panorama. Mean log loss dropped by 0.006 bits while Brier score increased. A paired bootstrap with 20,000 draws of stations within each mission gave a 95% percentile interval of -0.071 to +0.052 bits for the difference. With one discordant decision the accuracy interval is highly discrete. The weaker agreement rule accepted one Apollo 17 panorama. Even deliberately mismatched near points matched or exceeded forced dual accuracy.

On 48 held-out regional simulation panoramas, skyline identified 41, distant only 42 and both experts 42. Loss fell from 0.704 to 0.687 to 0.670 bits. The pooled head achieved 42 and 0.667 bits.

## Where the hierarchy fails

The [correspondence diagnostic](recall.csv) uses true camera poses to identify the nearest reference heading and visible target cells across six held-out NAC regions. Each percentage counts correlated landmarks, so sample sizes in this table should not be used as independent trials.

| Training | Near top 1 / top 8, 3,561 points | Distant top 1 / top 8, 3,299 points |
|---|---:|---:|
| Near only | 4.10% / 25.02% | 6.85% / 39.56% |
| Distant only | 4.24% / 25.81% | 19.46% / 80.90% |
| Pooled | 4.77% / 33.67% | 18.64% / 79.42% |

At the true station on 494 usable regional simulation frames, median absolute yaw error rose from 0.675 degrees to 2.494 degrees. Pitch rose from 0.112 to 0.513 and roll from 0.317 to 0.473. A follow-up decomposition found only 11 changes of winning attitude hypothesis. Retaining the original skyline angles at the newly selected hypothesis gave 0.644 degrees median yaw error. Refining angles within the original winning hypothesis gave 2.502 degrees. Continuous adjustment accounted for most of the damage. [Angle errors](angles.csv)

Mean horizontal error in metres, conditional on knowing the station, follows below. The regional test uses the skyline hypotheses. The local test starts from a perturbed attitude at each of 24 sites with 8 m and 30 m offsets. Each column contains 48 sweeps. [Per-sweep errors](position.csv)

| Method | Regional | Local |
|---|---:|---:|
| Station center or gated dual | 33.062 | 19.000 |
| Both experts | 33.072 | 18.893 |
| Positive agreement | 33.004 | 18.984 |
| Single attitude without uncertainty | 33.729 | 18.681 |
| Pooled | 33.042 | 19.010 |
| Shifted near correspondences | 33.614 | 19.129 |

In a [post-freeze simulation diagnostic](diagnostic.csv), replacing fitted angles with exact rotations gave 18.929 m without angular broadening and 18.747 m with it. Reference heading selection and the shortlist stayed fixed. Even perfect rotation at projection time recovered little translation.

A second [simulation control](oracle.csv) supplied the exact projected location of each map point passing the visibility check, with unit weight. This uses ground truth for both association and confidence. With angular broadening, error fell to 12.69 m with refined angles and 12.05 m with exact angles. At 8 m displacement the latter error was 3.80 m, and at 30 m it was 20.29 m. Only 893 sampled near points survived across 48 sweeps, leaving 16 sweeps with none. The solver can use correct correspondences but the fixed heading and patch sampling leave gaps. A useful next test would compare denser, overlapping reference headings at equal match budgets and measure visibility before fitting pose.

## Training and inference

We used [translated regional simulations](../metric_reprojection/README.md) and [local terrain reconstructions](../range_learning/README.md). Each head starts from the same initialization and trains independently for 14 epochs with AdamW, cell cross-entropy and a subcell pixel loss. Only the generic frozen DINOv2 features are shared. At horizontal map distances over 4 m and below 100 m the near head has 45,139 pairs. The distant head has 48,993 at 100 m or more. The pooled control has all 94,132 pairs. The control matches single-head architecture and epochs. The dual system has twice the trainable capacity and each specialist sees fewer labels. [Training trace](training.json)

For each candidate and frame, start with three skyline attitudes. For each attitude sample 64 map points from the nearest 15-degree heading. Retain eight candidate cells per point across two illumination references. Fit rotations using distant points at the station center, penalizing departures from each skyline mode. Weight modes by softmax of twice the sum of skyline and distant scores. Use a scalar approximation for within-mode angular variance,

    variance = 1 / (1 / radians(2)^2 + support * (focal_length / 20)^2).

Support is the sum of soft inlier probabilities divided by eight. This is a heuristic for patch correlation. The near likelihood broadens the 20-pixel kernel by adding squared focal length times angular variance to its variance. Fit one 3D translation per panorama and station under this pose mixture. Sum log evidence over frames divided by the square root of group size after integrating over modes. Frames without a usable skyline contribute zero. Scores approximate evidence and have no guarantee of probability calibration.

We selected the positive near weight by station log loss on even regional simulation blocks, which also supply training examples. The smallest tested weight won. To test a translation, fit on alternating frames and measure the gain on the other half in both directions. Threshold the smaller gain at the distant winner for panorama classification or at the known station for the position diagnostic. Minimize mean error relative to center with equal weight on regional simulation and two local calibration regions excluded from training. All finite operating thresholds through 1 performed worse than the reject-all control. [Grid](config.json)

## Reproduction

From dual/ with Python 3.11+ and NumPy, run `python study.py` and `python audit.py`. These verify the freeze, replay the score archives, check the earlier skyline decisions, and summarize the archived landmark and exact-angle tests. The published weights and scores allow replay without the original server.

Full generation needs the earlier simulation, feature and terrain archives on the original server and one CUDA GPU. Run `python experts.py`, `python hierarchy.py fit` and `python study.py fit`. Preserve the calibration outputs before running `python hierarchy.py test` and `python diagnose.py` and `python oracle.py`. The [freeze](freeze.sha256) and [test manifest](archive.sha256) describe the original files. Retraining and GPU reductions can change hashes and small numerical details.
