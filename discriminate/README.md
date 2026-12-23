# Does marginalizing nuisance variables improve lunar station recognition?

The marginalized renderer corrected the only error on held-out simulation, reaching 48/48. It introduced one error on masked Apollo film and corrected none, scoring 45/52. I would retain the independent pivot model for an isolated panorama.

[Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/4d623f6) · [Protocol](plan.md) · [Method and replay](methods.md) · [Calibration](config.json) · [All metrics](metrics.csv) · [Apollo decisions](apollo.csv) · [Simulation decisions](simulation.csv)

## Frozen comparison

Each panorama yields one station decision within its known mission or simulation region. The last three columns cover Apollo. Pair wins count queries where the true candidate beats the baseline's strongest alternative among the three geographically nearest wrong stations.

| Model | Sim /48 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Pair wins /52 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot | 47 | 11 | 15 | 20 | 46 | 47 | .6884 | .1967 |
| Previous optimized renderer | 47 | 11 | 14 | 20 | 45 | 46 | .6823 | .1985 |
| Marginalized, hard negatives | 48 | 11 | 14 | 20 | 45 | 46 | .7098 | .2114 |
| Marginalized, full-list loss only | 48 | 11 | 14 | 20 | 45 | 46 | .7098 | .2114 |
| Maximum, separately calibrated | 47 | 11 | 15 | 20 | 46 | 47 | .6869 | .1965 |
| Maximum, marginal model weights | 48 | 11 | 13 | 19 | 43 | 45 | .7517 | .2368 |
| Regional map only | 48 | 11 | 14 | 20 | 45 | 46 | .6810 | .1948 |
| Local map only | 47 | 12 | 14 | 19 | 45 | 46 | .7349 | .2287 |
| Reflected image control | 47 | 11 | 15 | 21 | 47 | 48 | .6720 | .1933 |
| Rendering without pivot logits | 25 | 1 | 2 | 5 | 8 | 26 | 2.6210 | .9378 |

The two calibration losses selected identical parameters for the combined model. The inverse temperature was 16, reflection subtraction 0.5 and additive weight 16. The simulation gain cannot be attributed to the extra pair loss. The separately calibrated maximum assigned much less weight to rendering (2) and omitted reflection subtraction. Using identical weights for both aggregators changes the comparison.

The only changed Apollo prediction was panorama 8 on Apollo 16, the same error as in the previous optimized renderer. The wrong site was 479 m from the target. Equal-station accuracy fell from 90.32% to 87.10%. The descriptive 95% paired bootstrap interval for the change was −9.68 to 0 percentage points. Mean top-choice confidence fell from .899 to .880. Pairwise log loss increased from .343 to .370. Swapping the roles of the original and reflected images yielded a higher count than the primary model. With so few changed decisions, this is a warning about the interpretation of image evidence.

## Geographic difficulty

Calibration used 48 simulated panoramas from even regions. Odd regions supplied the 48 test cases. Apollo has appeared in earlier studies. Its results assess a frozen method on existing missions with known candidate maps.

| Split | Median selected rival distance | Pivot beaten by selected rival | Strongest wrong site among nearest three |
|---|---:|---:|---:|
| Calibration | 4.02 km | 1/48 | 24/48 |
| Held-out simulation | 4.57 km | 0/48 | 18/48 |
| Apollo | 0.60 km | 5/52 | 41/52 |

The simulation contained no pair of distinct stations within 2.5 km. The single simulation correction was against a competitor outside the nearest three. An [exploratory breakdown](geography.csv) found that 34 Apollo queries had a selected competitor within 1 km. On these the baseline scored 30/34 and the new method 29/34. Both scored 16/18 on the remainder. The nearby rivals used for calibration seldom challenged the baseline.

## Exploratory displacement test

After the Apollo results, we held the fitted settings fixed and introduced four geographic alternatives around the actual synthetic camera location. This diagnostic isolates the interior rendering score using only the regional map. All five candidates receive the same true camera attitude before the seven small rotation perturbations. We omit pivot logits and retain the fitted reflection contrast. The four positions lie at right angles from a seeded random bearing. Each count asks whether the correct position beat all four alternatives.

| Displacement | Marginalized /48 | Maximum /48 | Reflected /48 |
|---|---:|---:|---:|
| 100 m | 7 | 12 | 1 |
| 300 m | 24 | 22 | 4 |
| 600 m | 30 | 31 | 2 |
| 1,200 m | 34 | 31 | 5 |
| 3,000 m | 36 | 33 | 5 |

At 100 m the regional grid spans just 1.25 samples between candidates. The true position won 113 of 192 individual comparisons but beat all four alternatives in only seven scenes. At 600 m it won 154 individual comparisons and beat all alternatives in 30 scenes. The true camera attitude was available in both cases. These repeated, dependent tests use a simulator with shading close to the renderer's own model and do not measure a rover's operational accuracy.

This result supports creating dense simulation neighborhoods with fine-scale query terrain before another Apollo evaluation. The primary study's local simulation branch used perturbed fine relief that the query renderer did not reproduce. A stronger test would independently perturb two high-resolution surfaces at matched spatial scales, sample alternatives from 80 m to 1 km, and hold out entire terrain regions.

See [displacement metrics](spacing.csv). Run `python -B spacing_audit.py` for the cached replay. To regenerate the diagnostic, place spacing.py next to sample_grid.py and run `CUDA_VISIBLE_DEVICES=1 python ../discriminate/spacing.py 1 3 5 7` from the original dense/ directory. Copy the spacing archives back here.
