# Multiscale terrain morphology and illumination-conditioned transport

**The model corrected one masked Apollo panorama. Balanced transport, independently estimated lighting and reflected terrain made the same correction.** The evidence does not establish a recognition gain specific to unbalanced transport. Solar azimuth was recoverable on simulated terrain when the station was known.

[Protocol](plan.md) | [Frozen weights and scoring rules](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/2ead714) | [Method](methods.md) | [Station scores](summary.csv) | [Predictions](predictions.csv) | [Paired comparisons](paired.csv)

## Frozen geographic comparison

We used 1,184 fiducial-masked photographs in 52 known panoramas at 31 stations. The search is within a known mission. The previous masked skyline confidence filter retained 1,108 photographs. The primary comparison shares a single candidate-specific skyline attitude per image. The missions have informed previous studies. Only synthetic observations were used to fit this experiment.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Loss in bits | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Matched skyline | 10 | 11 | 20 | 41 | .966 | .255 |
| Transport without skyline score | 0 | 1 | 2 | 3 | 3.671 | .948 |
| Skyline plus unbalanced transport | 11 | 11 | 20 | 42 | .977 | .254 |
| Balanced transport | 11 | 11 | 20 | 42 | .972 | .255 |
| Fixed patch correspondence | 10 | 11 | 20 | 41 | .988 | .261 |
| Independent Sun per frame | 11 | 11 | 20 | 42 | .976 | .254 |
| Coarse scale alone | 11 | 11 | 20 | 42 | .972 | .253 |
| Unsigned morphology alone plus skyline | 10 | 14 | 21 | 45 | 1.003 | .263 |
| Reflected rendering, full coefficient | 11 | 11 | 20 | 42 | .981 | .255 |
| Archived masked robust bundle | 11 | 16 | 21 | 48 | .824 | .125 |
| Bundle plus transport | 11 | 16 | 21 | 48 | .820 | .121 |
| Bundle plus reflected transport | 11 | 16 | 21 | 48 | .819 | .121 |

The full method changed Apollo 15 group 4 from station index 8 to the correct index 7. Balanced transport, independent lighting and reflected references changed exactly the same decision. Resampling stations within each mission 20,000 times gave a paired 95% percentile interval of 0 to +5.66 percentage points for accuracy and -0.024 to +0.045 bits for the loss difference versus skyline. One changed decision supplies little evidence. The cross-panorama bundle can also introduce dependencies between stations. We added the new score to archived bundle logits without refitting the graph.

The skyline baseline sums unclipped top-pose scores. Earlier studies used different baselines. The [semantic comparison](../semantic/README.md) clipped standardized scores, leaving 11 tied decisions. Its other 41 predictions agree with this baseline. The [coverage study](../coverage/README.md) used three skyline modes. The 41/52 figure here is specific to the one-pose comparison.

## Did the morphology match the terrain?

The unsigned arm discards signed gradient and signed Laplacian channels. It was a prespecified secondary control. Its calibrated coefficient was 8 compared with 4 for the full model. At coefficient 4 it identified 44/52. At 8 it corrected four low-margin errors but increased log loss. Three corrections came from Apollo 16, two at the same station.

In a [post-freeze diagnostic](reflection.csv) the reflected unsigned arm identified 44/52 at coefficient 8. It reproduced three of the four corrections. At coefficient 4 the reflected arm identified 43/52. The extra hit with the original terrain is insufficient to establish spatial recognition. Reflection preserves many texture statistics and changes the overlap mask, so it is an imperfect control. The unsigned arm was one of several comparisons and was not selected as a replacement model.

## What did the model learn about sunlight?

Held-out simulation includes 48 sweeps at different sites from training and calibration. Each has one lighting condition and 12 candidate stations. Skyline and the full method both identified 41/48. Transport without the skyline score identified 10/48 versus 3/52 on Apollo. Even without the skyline score, each terrain rendering uses its station-specific skyline pose.

At the true simulated station, we selected the best of 16 Sun hypotheses. Azimuth success means the nearest of eight directions, within 22.5 degrees. The two elevations are 8 and 28 degrees.

| Method | Correct azimuth /48 | Median azimuth error | Correct elevation /48 |
|---|---:|---:|---:|
| Unbalanced transport | 26 | 19.6 degrees | 28 |
| Coarse scale | 26 | 19.6 degrees | 26 |
| Balanced transport | 23 | 24.7 degrees | 24 |
| Fixed patch correspondence | 24 | 22.8 degrees | 25 |
| Unsigned morphology | 16 | 49.8 degrees | 30 |
| Reflected rendering | 18 | 40.4 degrees | 24 |

Uniform guessing would average six correct azimuth bins. The full method identified 16/24 low-Sun and 10/24 high-Sun azimuth bins. Elevation was much less reliable. We did not use an independent Apollo solar-angle reference. [Solar estimates](solar.csv) and [summary](sun_summary.csv).

## Reproduction

From morph_ot/ with Python 3.11+ and NumPy, run `python study.py`, `python audit.py` and `python diagnostic.py`. These replay the archived transport scores, verify calibration, hashes and pose alignment, and reproduce the paired comparisons and follow-up. Full image processing and training used one Joshi GPU. See [methods](methods.md) for generation instructions and scope.
