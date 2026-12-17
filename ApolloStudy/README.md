# Shared-Yaw on Apollo 15 photographs and DESPINA references

**The LunarSim advantage did not transfer reliably.** On the original Galatea Apollo benchmark, global NetVLAD averaged 20.56% station Recall@1 across three fine-tuning seeds. Applying the tilt-corrected Shared-Yaw matcher to those same backbones averaged 14.30%. It scored lower on each of the three seeds. Keep global NetVLAD as the reference method on this task.

## Data and scoring

I used the archived Apollo 15 benchmark on joshi with all 261 processed real photographs from 14 panoramas, 108 synthetic DESPINA seed-0 images and 108 matching shaded DEM images. Each gallery covers nine stations at twelve headings spaced 30 degrees apart. The query and reference domains differ. This evaluates photo-to-render retrieval. There is no real-to-real test here.

The [Galatea protocol](https://github.com/RaunakDune/galatea-lunar-vpr/blob/336aba3ea752fec6cb03dff03dda772742e1a3e3/src/apollo/apollo_r2r.py) counts a hit when the highest-scoring view belongs to the correct station. Station 8 is merged with ALSEP. The SEVA panoramas and stations without rendered references are excluded. R@5 allows any of the top five **views** to come from the correct station. Uniform random selection gives 11.11% R@1 and 45.17% R@5. This task differs from the LunarSim distance-and-heading test, so absolute percentages cannot be compared directly.

I extracted features again on one P40, without retraining models or regenerating views. For the three historical NetVLAD checkpoints and zero-shot SALAD, all 2,088 top-one view choices matched their archived counterparts across the two galleries. Maximum absolute discrepancy on the stored scores was below 0.0000002. No station ID, heading, lighting, panorama grouping or membership label enters ranking.

## Results on the DESPINA gallery

| Matcher and backbone | R@1 | Station-balanced R@1 | R@5 | Unlisted R@1 |
|---|---:|---:|---:|---:|
| Global NetVLAD v1, mean of 3 seeds | 20.56 | 20.39 | 51.72 | 21.51 |
| Shared-Yaw with tilt fit, same v1 backbones | 14.30 | 13.76 | 39.08 | 16.31 |
| Global NetVLAD v2, seed 0 | 11.11 | 10.95 | 50.96 | 9.22 |
| Original 70° Shared-Yaw, v2 NetVLAD | 11.49 | 12.82 | 32.57 | 14.18 |
| Original 70° plus tilt fit, v2 NetVLAD | 8.43 | 9.21 | 34.10 | 9.93 |
| 49° Shared-Yaw without tilt fit, v2 NetVLAD | 9.20 | 11.06 | 34.87 | 10.64 |
| **49° Shared-Yaw with tilt fit, v2 NetVLAD** | **13.41** | **14.76** | **38.70** | **15.60** |
| 49° independent rotations with tilt fit, v2 NetVLAD | 13.41 | 14.82 | 37.16 | 14.18 |
| 49° visual bands only, v2 NetVLAD | 11.11 | 13.81 | 32.18 | 12.06 |
| 49° Shared-Yaw with exact reference DEM contours, v2 NetVLAD | 12.64 | 13.89 | 37.16 | 13.48 |
| Global softmax endpoint v2 | 11.11 | 11.32 | 47.51 | 12.77 |
| 49° Shared-Yaw with tilt fit, v2 softmax backbone | 11.11 | 12.35 | 38.70 | 12.77 |
| Zero-shot SALAD | 11.11 | 9.54 | 44.83 | 15.60 |

Percentages are frame-weighted unless marked station-balanced. The v1 mean averages seed-specific accuracies without ensembling descriptors. v1 and v2 describe the LunarSim training runs. The references are identical across runs.

### What changed at the query level?

On the planned v2 comparison, the corrected matcher rescued 29 of NetVLAD's misses and lost 23 of its successes. This gave 35/261 versus 29/261, a gain of 2.30 points. The gain occurred at four stations, with two ties and three losses. The exact two-sided paired sign-flip test over station blocks gave p = 0.6875 for frame-weighted accuracy and p = 0.2969 with equal station weights. These checks assume station-level sign symmetry. There are only nine clusters. Seven of nine stations favored the historical global v1 baseline over the v1 Shared-Yaw mean.

Station 2 alone went from 5 to 13 hits. Removing its queries after the fact leaves 22/224 (9.82%) for Shared-Yaw and 24/224 (10.71%) for NetVLAD. Sharing yaw versus allowing independent rotations gained six correct frames and lost six. The proposed coupling showed no net benefit here. The top five v2 Shared-Yaw results covered an average of 3.13 distinct stations versus 3.95 for global NetVLAD, which limits opportunities to recover the correct station.

### Reference-generator overlap

The [DESPINA implementation](https://github.com/RaunakDune/despina-implementation-update/tree/157aec6b60d39cba9e7401f4840864c4f3679849) learns appearance from Apollo imagery. I reused the prior audit's numeric mission, magazine and frame-ID match to the six archived main-run manifests. The script verifies that each query ID maps to the expected station. The split pertains to the rendering pipeline. It does not indicate direct supervision of these retrieval models. The exact generator checkpoint provenance was not independently verified.

| Manifest membership | Photos | v2 global hits | v2 Shared-Yaw hits | v1 global R@1 | v1 Shared-Yaw R@1 |
|---|---:|---:|---:|---:|---:|
| Training | 98 | 14 | 13 | 17.69% | 11.56% |
| Validation | 22 | 2 | 0 | 27.27% | 18.18% |
| Neither list | 141 | 13 | 22 | 21.51% | 16.31% |

On the unlisted subset the v2 gain was 6.38 points (station-block p = 0.2813). All nine stations have training-listed photographs. Nearby frames may share scenery or panorama membership. This subset cannot establish independent generalization to a new mission or location.

### Checks on the failure

- The unchanged detector places the boundary within the first three rows for 45.50% of Apollo columns and 42.96% of DESPINA columns. This motivates checking camera and detector mismatch. It is not an annotated error rate.
- The nominal-camera tilt fit is still approximate. It adjusts contour elevation, leaving the patch features unrectified. The photographs have no individually calibrated camera pose in this test.
- A positive control compares each generated image's detected contour to every exact DEM skyline at the nominal orientation using direct RMS error. It retrieves its source view 87/108 times (80.56%) and source station 93/108 times (86.11%). Median source-view RMSE is 0.92 pixels on a 256-pixel grid. This is a reference consistency check only. Supplying the DEM contours directly for Apollo retrieval still produced just 12.64% R@1 on v2.
- On the shaded gallery, the corrected matcher scored 13.79% versus 11.88% for global v2, and 14.94% versus 12.90% for global v1. The station-balanced result on v1 favored the global model, 16.62% versus 15.02%. The shaded comparison does not establish a benefit from diffusion imagery.
- In a follow-up, re-ranking only the top ten views from the matching global NetVLAD improved v2 to 15.33% (40/261). The v1 three-seed mean remained below baseline at 14.56%. The original v2 ranking was retained only for candidate selection. These results were computed after reading the main scores.
- The [renderer](https://github.com/RaunakDune/galatea-lunar-vpr/blob/336aba3ea752fec6cb03dff03dda772742e1a3e3/src/apollo/render_a15.py) uses station-specific observation times. A sensitivity analysis permuting station labels only within three approximate Sun-elevation groups gave a null mean of 14.18% for v2 Shared-Yaw, above the observed 13.41%. The one-sided upper-tail fraction was 0.611 over 288 assignments. This assumes exchangeability within groups. It cannot identify the causal effect of lighting.

**Research implication.** Retain the LunarSim result as a controlled synthetic finding. The next discriminating experiment is to measure the relative yaw and skyline registration errors on a manually verified set of overlapping Apollo and rendered views, before further tuning retrieval. For confirmatory tests, isolate an entire mission from reference-generator training and render all candidate locations under the same Sun conditions.

## Files

[Reproduction instructions](Reproduce.md) · [Evaluation plan](Plan.md) · [All metrics](results/summary.csv) · [Paired differences](results/paired.csv) · [Station counts](results/station_hits.csv) · [Per-frame predictions](results/predictions.csv) · [Follow-up checks](results/diagnostics.csv)

