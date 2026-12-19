# How much does the pose graph depend on nearby observations?

The original graph identified 49 of 52 Apollo panoramas. Removing other panoramas at the query station reduced this to 48. With a 1 km exclusion the graph made exactly the same 52 station choices as independent localization, scoring 46. The same pattern of agreement at 1 km held after masking the film marks.

[Protocol](plan.md) · [Freeze before evaluation](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/63f792e) · [Per-query decisions](decisions.csv) · [Metrics](metrics.csv) · [Selection ranges](selection.csv)

## Apollo results

We kept the query, removed all other panoramas within the indicated radius, and recomputed messages from scratch. Every candidate station remained available. The query could still receive information from more distant panoramas. The independent model uses a single panorama with camera pivot adjustment. The graph uses reciprocal terrain projections and robust pair scores.

| Inputs and context | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | Isolated |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original independent | 11 | 15 | 20 | 46 | .614 | .153 | 52 |
| Original full graph | 13 | 15 | 21 | 49 | .481 | .090 | 7 |
| Exclude same station | 12 | 15 | 21 | 48 | .508 | .105 | 9 |
| Exclude through 1 km | 11 | 15 | 20 | 46 | .605 | .147 | 15 |
| Masked independent | 11 | 15 | 20 | 46 | .688 | .197 | 52 |
| Masked full graph | 10 | 16 | 21 | 47 | .580 | .138 | 8 |
| Exclude same station | 10 | 15 | 21 | 46 | .622 | .159 | 11 |
| Exclude through 1 km | 11 | 15 | 20 | 46 | .676 | .189 | 19 |

The original graph corrected four independent errors and introduced one. On Apollo 16 the correction and the new error cancelled. At 1 km, 37 original queries still had a link. Probability scores improved slightly over independent localization even though no station decision changed. Both versions also scored 46 at 0.5, 2 and 5 km. Equal counts can hide different errors.

Randomly deleting the same number of panoramas as the 1 km exclusion averaged 49.26 correct on original images and 47.07 on masked images over 100 draws per query. This controls the number of nodes. It leaves more queries connected and does not control match quality or degree.

The original full-graph replay matched all published [choices and confidences](../geograph/apollo.csv) within numerical tolerance. The masked comparison uses all available pair proposals with the original 48-match cap per edge. The [earlier masked study](../marginal/README.md) excluded conflicting and held-out tracks and reported 48/52. Its 48 and the 47 here come from different edge inputs. Masking also changes which matches are found.

## One panorama per station

We enumerated every selection separately for each mission. The table gives the mean number of correct stations and the minimum and maximum across selections. Each station contributes one decision per selection.

| Mission | Selections | Original | Masked |
|---|---:|---:|---:|
| Apollo 15 | 18 | 8.33/9 (8–9) | 7.22/9 (7–8) |
| Apollo 16 | 24 | 11/11 (11–11) | 10.50/11 (10–11) |
| Apollo 17 | 1,536 | 10.33/11 (9–11) | 10.35/11 (9–11) |

For a matched comparison we averaged each query over its appearances, then averaged queries within each of 31 stations and weighted stations equally. The last row uses 500 random orderings per mission, accepting a panorama only when all retained sites were more than 1 km away.

| Context | Original | Masked |
|---|---:|---:|
| Independent | 90.32% | 90.32% |
| Full | 94.09% | 91.94% |
| One per station | 95.70% | 90.57% |
| Query exclusion through 1 km | 90.32% | 90.32% |
| All pairs separated by over 1 km | 90.32% | 90.63% |

The original graph retained a benefit with one observation per station. That result weakened under masking. Removing duplicates can also remove misleading evidence. The 95% descriptive station-bootstrap interval for the change from full to one per station was −3.23 to +9.14 percentage points on original images. For the 1 km query exclusion it was −13.44 to +5.38 points. Overlapping graphs and only three missions limit the inference. The repeated selections provide sensitivity checks on the same photographs.

## Which links mattered?

In an [exploratory check](edge_audit.csv) after evaluation, we kept all nodes and filtered the original edges by true endpoint distance. The 34 edges within 1 km reproduced every full-graph decision. The 49 longer edges alone reproduced every independent decision. The 14 same-station edges alone scored 47. The 20 edges between distinct stations within 1 km scored 49, with different individual decisions from the full graph. True separation is an evaluation aid unavailable to a rover before localization. These results support local overlap as a useful source of evidence. They do not establish a universal distance threshold.

## Simulation and geographic scope

Refitting on simulation regions 0, 2, 4 and 6 reproduced the [published parameters](config.json) exactly. The unary temperature coefficient was 1.463984 and the edge weight was 4, the upper end of the tested grid. The closest evaluation station to a calibration station was 224.7 km away for odd simulation regions and 645.3 km away for Apollo. Each region had its own graph.

| Held-out simulation | Independent | Full | Same station excluded | 1 km exclusion | 5 km exclusion |
|---|---:|---:|---:|---:|---:|
| Complete sweeps /48 | 47 | 48 | 48 | 48 | 48 |
| Six-frame halves /96 | 85 | 89 | 86 | 86 | 83 |

The halves reuse the complete scenes. Simulated overlap proposals favor nearby synthetic stations. Their spacing and visibility differ from Apollo. The 1 km test removed no additional synthetic neighbors beyond same-station peers in these blocks.

This is geographic separation of calibration sites and of observations during graph inference. Apollo has been examined in prior studies. The candidate list, mission and panorama membership are known. Station labels define the folds and score the answers. The [image retrieval stage](../multibase/sources.md) built its visual vocabulary and shortlist across each mission before exclusion. We held those proposals and per-panorama observations fixed. The test cannot establish end-to-end performance on a new mission or with a vocabulary built solely from retained photographs. Redundancy here refers to repeated panoramas at a station. Images within a retained panorama were kept together.

## Replay

From this directory with Python 3.11 or later, NumPy and one BLAS thread, run

    python -B validation_geo.py
    python -B audit_geo.py
    python -B edge_audit.py

To repeat calibration, run `python -B validation_geo.py train` in a separate copy of this folder without freeze.sha256. Compare config.json byte for byte. The evaluation checks the manifest. The audit checks fold membership, full replay, normalization during inference, exhaustive selection counts and paired results. All maximum message residuals were below 1e-9. The edge audit also verifies the original exclusion predictions from previously archived factors.

The compressed CSV files contain each query, retained node IDs, scores, confidence, degree and message residual. Group and station indices are zero-based within mission. In metrics.csv, all weights queries equally and station weights stations equally. Gains and losses are sums of paired changes in correctness with those weights before division by n.
