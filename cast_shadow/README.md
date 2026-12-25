# Do cast shadows help identify a lunar station?

**The shadow model made the same 52 Apollo station choices as local shading alone.** Moving the predicted shadow edges nine pixels also left every choice unchanged. Keeping the direction of brightness changes helped recover the Sun in simulation and gave a more promising result on photographs than ignoring that direction.

[Protocol frozen at e47e5bb](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/e47e5bb) ? [Methods and replay](methods.md) ? [All scores](summary.csv) ? [Paired intervals](paired.csv) ? [Predictions](predictions.csv)

## Frozen evaluation

Training and calibration used separate simulated regions, each with 24 stations and four lighting conditions. The test used 48 additional simulated stations and 1,184 fiducial-masked photographs in 52 panoramas at 31 Apollo stations. Of these photographs, 1,108 passed the skyline threshold. The candidate set is restricted to the known mission. Previous experiments used these same Apollo panoramas.

| Station score | Simulation /48 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Apollo bits | Apollo Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skyline | 41 | 10 | 11 | 20 | 41 | 0.966 | 0.255 |
| Skyline + local shading | 44 | 10 | 14 | 19 | 43 | 1.015 | 0.266 |
| Skyline + shading and shadow boundaries (primary) | 45 | 10 | 14 | 19 | 43 | 1.014 | 0.268 |
| Shifted shadow boundaries | 45 | 10 | 14 | 19 | 43 | 1.012 | 0.266 |
| Reversed shadow polarity | 44 | 11 | 14 | 19 | 44 | 1.013 | 0.264 |
| Skyline + signed gradients | 45 | 11 | 15 | 19 | 45 | 0.976 | 0.258 |
| Skyline + unsigned gradients | 43 | 10 | 12 | 21 | 43 | 1.061 | 0.284 |
| Separate Sun per frame | 43 | 11 | 13 | 21 | 45 | 0.951 | 0.237 |
| Shading and boundaries without skyline score | 40 | 4 | 5 | 9 | 18 | 2.862 | 0.820 |
| Masked robust bundle | n/a | 11 | 16 | 21 | 48 | 0.824 | 0.125 |
| Bundle + shading and boundaries | n/a | 10 | 16 | 19 | 45 | 0.971 | 0.141 |

Lower log loss in bits and Brier scores are better. The primary model corrected five skyline errors and introduced three. The paired 95% station bootstrap interval for the accuracy change was -8.5 to +16.4 percentage points. Apollo 15 exchanged two successes for two errors between stations 7 and 8. Apollo 16 gained three correct answers and Apollo 17 lost one. [Individual changes](differences.csv).

The full model improved simulation log loss from 0.671 to 0.377 bits. On Apollo, mean top confidence rose from 80.9% to 83.3% while both probability scores worsened. Adding the same evidence to the robust bundle lost three correct answers without a gain. Local shading alone produced the same bundle total. Keep the bundle as the reference estimator.

## Which information transferred?

**Gradient polarity.** With the skyline used for pose alignment only, signed gradients recognized 18/52 Apollo panoramas and unsigned gradients recognized 6/52. The [exploratory paired comparison](secondary.csv) found 16 gains and four losses, with an accuracy difference interval of +5.7 to +40.4 percentage points. Signed gradients still gave worse log loss (3.541 versus 3.303 bits). With the skyline score included the advantage fell to two panoramas and the interval included zero. These separately trained variants differ in weights as well as polarity. The intervals are descriptive and unadjusted for multiple comparisons.

**Solar direction.** Given the correct simulated site, signed gradients recovered the nearest of 12 azimuth bins in 29/48 cases, versus 11/48 unsigned. The median error fell from 75.5 to 10.4 degrees. The combined intensity rendering reached 31/48, yet scored only 41/52 for Apollo localization. The primary model recovered 27/48 azimuths and 30/48 elevations. In a [follow-up](known_sun.csv), supplying the true simulated Sun bin left primary fused accuracy at 45/48. Apollo solar angles were unavailable for independent verification. [Sun estimates](solar.csv).

**Shadow geometry.** The training fit gave little weight to signed shadow boundaries and zero to unsigned ones. Even though the [predicted boundary support](support.csv) was substantial at low solar elevations, those edges failed the displacement and reversal controls. A nonzero response measures a predicted shadow, not agreement with a photograph. At Apollo 15 the least complete 2 km terrain window had 61% native coverage. Apollo 16 and 17 had complete windows. Resolution, small occluders, coarse Sun sampling and pose errors remain possible explanations.

A useful next test would obtain independent Sun directions and manually annotated shadow edges in a fresh set of photographs. Compare predicted and measured edge locations and polarity at the known station before attempting retrieval. That separates a rendering error from a lack of geographic information in accurately predicted shadows.
