# Marginalizing camera attitude over terrain boundaries

**Later correction.** This study used a focal length that was about 6% too short for most photographs. With the [measured value](../measured_focal/README.md) the robust bundle still identifies 48/52, but the skyline score alone rises from 42/52 to 46/52. The advantage of the bundle over the skyline score is no longer supported.

**The masked robust bundle identified 48 of 52 Apollo panoramas. Summing over attitude paths identified 44.** The bundle made the same station choices as its input graph. On Apollo the attitude sum made the same choices as the single best path. Neither refinement added a station correction over its immediate baseline.

[Published freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/5f80cb7) · [Protocol](plan.md) · [Methods and replay](methods.md) · [Calibration](config.json) · [Apollo predictions](apollo.csv) · [Numerical audit](audit.txt) · [Attitude support](support.txt)

## Frozen comparison

We reprocessed all 1,184 photographs in 52 known panoramas at 31 stations. The candidate set is the known mission. Each method used the same masked photographs, film calibration and panorama membership. Of these images, 1,108 met the skyline confidence threshold. Every panorama had at least one adjacent rotation link, totaling 970. Station scores were learned on simulation alone. These missions have been used in earlier research.

| Model | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Attitude sum without boundaries |10|12|20|42|.886|.266|.114|
| Independent frames with boundaries |10|11|21|42|.985|.276|.126|
| Best attitude path |10|13|21|44|.917|.253|.089|
| **Marginalized attitude + boundaries** |10|13|21|44|.896|.258|.098|
| Reflected boundaries |11|13|21|45|.879|.260|.150|
| Independent pivot |11|15|20|46|.688|.197|.114|
| Cross-panorama pose graph |11|16|21|48|.582|.132|.054|
| **Robust bundle** |11|16|21|48|.571|.125|.043|

The bundle corrected four errors relative to the attitude model and lost none. One correction was on Apollo 15 and three were on Apollo 16. Accuracy differed by 7.69 percentage points. A descriptive 95% interval from 20,000 paired station resamples within missions was 1.85 to 14.89 points in favor of the bundle. With only four discordant decisions and stations linked through a common graph, the interval should be interpreted cautiously. Above 90% confidence, the bundle got 35 of 35 right and the attitude model got 35 of 38 right. See [all paired comparisons](apollo.txt).

The bundle has access to other panoramas and five position hypotheses. The attitude model uses a single panorama at a station center. This is a pipeline comparison. Within the new model, adding boundaries corrected two decisions over sky alone. Horizontal reflection retained those corrections and added one. The data do not establish that geographically correct boundary alignment caused the gain.

## Masking and numerical validation

We reran the previous bundle implementation on the historical unmasked inputs and reproduced its three sets of station logits. The historical result was 49/52. Rebuilding the masked features and graph changed three decisions, two losses on Apollo 15 and one gain on Apollo 16. Masking affects real terrain and feature selection as well as film marks. The comparison cannot identify which pixels were responsible.

All 193,840 within-panorama ray observations and 19,916 cross-panorama endpoints passed the check against the exclusion disks and keypoint buffer. The graph used 72 panorama links and 3,221 fitting tracks. We held out 806 cross-panorama tracks before graph inference. No panorama required the no-track fallback.

**Post-freeze validation adjustment.** Six of 12,502 first-pose boundary scores exceeded the original archive comparison tolerance of 0.00001. The maximum difference was 0.000181. Only the check was relaxed to 0.001. Model weights, generated observations and predictions were unchanged. A separate audit found one reflected-control discrepancy of 0.001257. Substituting the archived first poses and boundary scores changed no primary or reflected station choices. Maximum absolute change in top confidence was below 0.000002. See [methods](methods.md) and [audit](audit.txt).

## Held-out simulation

Every arm of the attitude experiment scored 41/48 across the four odd terrain blocks. The full model and the best path chose different incorrect stations once on block 7. Mean log loss was .447 for the full model, .461 for the best path, .455 for independent frames, .483 without boundaries and .489 with reflected boundaries. Only 20/48 panoramas had adjacent rotation evidence. One lighting condition was used per terrain block, covering both elevations and opposite azimuths. These are not paired lighting comparisons. [Simulation scores](simulation.txt) and [decisions](simulation.csv).

The forward-backward diagnostic asks whether the true heading was represented in the three candidates, conditional on the labeled station. Of 494 usable frames, the strongest skyline mode was within 5° on 307. At least one candidate met that tolerance on 353. The posterior mode did so on 306. The candidate set therefore contained alternatives worth investigating, but the model rarely selected them reliably. This diagnostic uses true station labels only after prediction.

On Apollo the conditional posterior changed the preferred attitude mode in 124 of 1,108 usable frames. Median highest mode mass was .99989. That is concentration within a truncated set, not a calibrated probability that the attitude is correct. This helps explain why summing paths and selecting one produced identical station choices. An independent validation set would be needed to test changes to the candidate generator or the rotation likelihood.
