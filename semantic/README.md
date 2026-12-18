# Terrain landmarks under changing solar illumination

The combined model recognized **36 of 52 fiducial-masked Apollo panoramas**. Skyline alone got 34 right. The combination increased log loss and a reflected map got 37 right. The results do not establish illumination-invariant recognition of specific terrain features.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/3de8442) · [Protocol](plan.md) · [Methods and replay](methods.md) · [Calibration](config.json) · [Apollo decisions](apollo.csv) · [Simulation decisions](simulation.csv) · [Numerical audit](audit.txt)

## Frozen Apollo test

We used all 1,184 photographs from 52 known panoramas at 31 stations. Candidates were restricted to the known mission. The estimator discarded low-confidence frames, leaving 1,108 usable masked photographs. The three missions have appeared in earlier experiments. The model weights came exclusively from simulations.

| Model | A15 /14 | A16 /16 | A17 /22 | Masked /52 | Unmasked /52 | Displaced mask /52 | Masked log loss | Masked Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Skyline |8|11|15|34|34|36|.748|.289|
| Skyline + depth boundaries |9|12|19|40|42|41|.759|.300|
| Skyline + surface folds |9|11|18|38|37|39|.852|.358|
| Skyline + candidate rims |10|10|13|33|33|34|.940|.400|
| Skyline + unoriented edges |9|11|19|39|40|41|.793|.325|
| Internal cues at skyline poses |5|3|10|18|19|25|2.121|.793|
| Combined without stability penalty |10|10|16|36|36|40|.974|.413|
| **Combined with stability penalty** |10|10|16|36|40|40|.881|.381|
| Combined with reflected terrain |10|9|18|37|42|39|.870|.355|

The three mission columns use the primary grid mask. The comparison with skyline alone yielded eight corrections and six regressions. A paired station bootstrap within each mission gave a descriptive 95% interval of −14.0 to +22.0 percentage points for the accuracy change. Calibration error increased from .088 to .132. The penalty improved log loss over the unpenalized combination, with identical masked station decisions.

The depth-boundary ablation was the most promising. It corrected seven skyline errors and introduced one. The gain was concentrated on Apollo 17. A [post hoc reflection test](boundary.txt) with exactly its original weights gave 37/52 for reflected versus 40/52 for correct boundaries, with an interval of −2.0 to +13.5 percentage points for the difference. Reflection tied the original at 42/52 without masking and edged ahead 42 to 41 with displaced disks. This weakens a claim of spatially precise landmark matching.

### Film controls

The primary mask used 353 rectified frames, 736 image-estimated grids and 95 nominal fallbacks. The displaced control removed almost exactly the same area, averaging 17,724.6 pixels versus 17,725. Masking changed four combined-model decisions relative to intact images, all from correct to incorrect. It also removes real terrain and changes the estimated camera attitude. The experiment cannot attribute those losses specifically to film marks.

This pipeline estimates attitude separately in each frame at the station center. It does not reuse the earlier pose graph or cross-panorama matches. The [earlier robust bundle](../continuous/README.md) scored 49/52 under a different protocol without these masks. Its score cannot serve as a matched baseline here.

## Paired solar experiment

Each of 48 held-out simulated panoramas was rendered four times. The original random azimuth is A and its opposite is B. The four columns share the same terrain, camera and nuisance realizations. Each entry counts correct stations out of 48.

| Model | 8° A | 8° B | 28° A | 28° B | Correct in all four | Mean log loss |
|---|---:|---:|---:|---:|---:|---:|
| Skyline |41|41|41|43|36|.446|
| Skyline + depth boundaries |43|42|43|43|39|.411|
| Skyline + surface folds |41|41|43|44|35|.375|
| Skyline + candidate rims |41|41|41|44|36|.450|
| Internal cues at skyline poses |32|29|28|28|18|1.463|
| Combined without stability penalty |42|40|44|43|36|.331|
| Combined with stability penalty |42|40|44|43|36|.346|
| Combined with reflected terrain |41|42|41|44|36|.462|

For the primary model versus skyline alone the mean log loss change was −.100. A paired resample retaining all four views per site gave a descriptive 95% interval of [−.163, −.045]. Accuracy changed by +1.56 percentage points [−.52, +3.65]. There are only four held-out geographic blocks.

The model penalized changes in logits across solar conditions. Its mean Jensen–Shannon divergence across lights was .090 nats, compared with .114 for skyline and .088 without the penalty. The penalty did not improve on the unpenalized combination in simulation. Depth boundaries yielded the most consistent correct predictions across all four conditions, an exploratory result among several ablations.

## Why the scores change

Even when the true station was given, median absolute heading errors were 4.00° and 1.05° under the two low solar directions. Both high-Sun errors were about 0.41°. In a [post hoc simulation diagnostic](stability.txt), we fixed every candidate pose to its first 28° solution and recomputed the internal scores. We compared centered candidate vectors at identical usable-frame support. Higher cosine similarity means more stable relative evidence.

| Cue | Opposite azimuth, refit / fixed | Changed elevation, refit / fixed |
|---|---:|---:|
| Depth boundaries |.584 / .717|.548 / .690|
| Surface folds |.470 / .590|.464 / .606|
| Candidate rims |.505 / .650|.473 / .615|

Attitude changes explain part of the instability. At a fixed pose the remaining differences include moving shadows and changes in visible contrast. A useful next test would estimate an attitude distribution from several views and average boundary evidence over that distribution. It should retain the spatial reflection and film controls and use a new holdout before making a recognition claim.
