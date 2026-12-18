# Global landmark discovery across lunar panoramas

The joint model identified **44 of 52 Apollo panoramas**. Independent camera proposals got 46 right and the earlier robust bundle got 49. The new score favored the correct station in only 22 of 44 Apollo comparisons where the truth was in the leading pair and there was evidence to distinguish them.

[Freeze before evaluation](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/eeec67d) · [Protocol](plan.md) · [Simulation grid](config.json) · [Apollo decisions](apollo.csv) · [Full numerical audit](replay.txt)

## Station recognition

The unit is a panorama. These are 1,184 photographs in 52 known groups across 31 labeled stations, with candidates restricted to the known Apollo mission. All three missions have been used in previous studies. Only the current calibration and comparisons were frozen. The two simulation protocols share terrain and must be reported separately.

| Method | Complete /48 | Split /96 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot |47|85|11|15|20|46|.614|.153|.060|
| Earlier pose graph |46|85|12|15|21|48|.505|.111|.072|
| Earlier robust bundle |46|85|13|15|21|49|.492|.099|.048|
| Earlier unbalanced transport |46|85|12|15|21|48|.496|.103|.045|
| Saved links only |48|87|13|13|20|46|.767|.171|.064|
| Geometry only |46|84|10|13|20|43|.768|.237|.111|
| Global discovery, fixed cameras |48|86|10|14|20|44|.751|.223|.083|
| Global discovery, joint fit |48|86|10|14|20|44|.713|.207|.110|

The last three columns cover Apollo. Lower is better. The independent pivot initializes all four new methods. The [earlier bundle](../continuous/README.md) and [transport study](../association/README.md) began with a pose graph. Their results compare entire pipelines. The fixed-camera and saved-link controls isolate the effects of pose feedback and expanding the search.

The joint fit corrected one pivot decision and spoiled three. It gave the same winning stations as fixed cameras on all three tests. Above 90% confidence it made four errors in 40 Apollo predictions, compared with zero in 34 for the pivot. Its log loss exceeded the robust bundle by .221. The descriptive 95% interval for that difference was [.028, .444] from 20,000 station resamples within missions. Shared observations connect stations, so these intervals cannot establish independent replication.

## Did the new evidence transfer?

A post-evaluation check examines the sign of the added log odds before combining them with the independent score.

| Test | Truth among leading two | No preference | Favored truth | Favored alternative |
|---|---:|---:|---:|---:|
| Complete simulation |48/48|0|40|8|
| Split simulation |88/96|0|80|8|
| Apollo |51/52|7|22|22|

Two Apollo 15 groups, four Apollo 16 groups and one Apollo 17 group had no fitting observations after exclusions. Among the 44 informative comparisons, using only saved matches favored the truth 29 times. Adding geometric candidates reduced this to 22. The multiplier selected in simulation amplified unreliable Apollo evidence.

## Which landmarks were real?

We replayed the simulator to recover physical identities. Precision and recall count pairs of observations assigned to the same physical point among the available fitting rays. Planted false detections never count as correct links. The original components are an audit reference only.

| Partition | Complete precision / recall | Split precision / recall |
|---|---:|---:|
| Original components |68.5% / 72.1%|68.4% / 37.9%|
| Saved links only |90.1% / 24.3%|88.3% / 17.2%|
| Geometry only |39.1% / 4.0%|32.5% / 2.4%|
| Fixed cameras |74.1% / 25.8%|61.0% / 16.6%|
| Joint fit |74.1% / 25.2%|66.9% / 16.6%|

Among true pairs missed by the original components, the candidate list directly contained 164/1,018 on complete sweeps and 1,301/10,932 on split sweeps. Clustering can also link observations transitively. Of all pairs inferred across original component boundaries, **71/328 (21.6%)** were correct on complete sweeps and **122/1,250 (9.8%)** on split sweeps. The added search produced mostly false associations even under simulation.

On Apollo the initial joint solve formed 2,494 landmarks from 11,342 available rays, including 871 landmarks seen in at least three panoramas. The partition implied 6,706 pairs, of which 868 crossed original component boundaries. Pose feedback added 727 and removed 1,293 pairs relative to fixed cameras. Apollo has no point-identity ground truth or surveyed camera positions for this test.

## Held-out geometry

A fifth of the old components were withheld before fitting. For each withheld track we triangulate from all but the last bearing and predict the last. Two-view cases rely on a single DEM-supported range. These tracks can contain mismatches.

| Median error in degrees | Independent | Saved links | Geometry only | Joint, same stations | Joint, final stations |
|---|---:|---:|---:|---:|---:|
| All 907 tracks |4.304|3.775|4.164|3.692|4.045|
| 278 with ≥3 observations |.728|.514|.719|.541|.551|

The joint fit improved bearing prediction over the pivot. Saved links alone gave smaller errors on longer tracks. Apollo 17 supplied 234 of those 278 tracks. Improved angular consistency did not yield better station recognition.

## Model and scope

1. Use the earlier observation pool and split for a matched comparison. Sort fitting rays by panorama, frame and bearing, discarding their old component assignments. Retain raw pairwise descriptor matches as optional evidence. Simulation uses the corresponding noisy generated links. The archive contains match endpoints, so features never proposed upstream and discarded conflicting components remain unavailable. Within-panorama camera proposals still use the earlier pivot pipeline.
2. Project each ray at the 10th, 50th and 90th DEM range percentiles into every other panorama. Use the nearest bearing within .055 radians at each depth, and include saved links. The mean camera center shortlists rays. Individual camera centers enter the exact pair score.
3. Compare both directions of DEM projection and the midpoint of the closest positive points on the rays. Let L be the minimum combined squared chord and log-range error after scaling. Weight each edge by DEM reliability, a saved-link factor and (1 + L)⁻². Normalize against competing observations in each direction with a null weight of .15. Take the geometric mean of the two conditional probabilities. This is a local affinity. It does not represent a posterior over all partitions.
4. Merge in descending affinity order above the selected gate, allowing at most one detection per panorama per landmark. Rebuild the partition in each of three rounds, alternating with robust 3D point, panorama translation and per-photo rotation fitting. Unmatched rays can stay single. This is approximate inference with hard partitions. A pair present in a partition can still be downweighted during pose fitting.
5. Compare the two leading independent station hypotheses for each panorama against corrected neighbors. Each query ray votes with its strongest directional match. The difference in mean votes adjusts the leading pair's log odds while preserving their combined probability. Identities affect this score through fitted neighbor poses. Refit geometry after station decisions. No search outside the leading pair is performed at this stage.

Regions 0, 2, 4 and 6 selected angular scale .032, saved-link factor 60 and gate .58 by mean pair F1 (.289) over eight region/protocol combinations. The selected positive multiplier was 16, the largest tested. Calibration log loss fell from .432 to .365. Regions 1, 3, 5 and 7 then yielded joint losses .030 and .464 for complete and split sweeps. No settings changed after the freeze.

The next experiment should test appearance verification before admitting new pairs. It needs descriptors for independently detected image features and a simulation that renders comparable appearance. Measure precision on newly proposed links separately from saved matches before trusting a station correction.

## Replay

Use Python 3.11+, NumPy and one BLAS thread. Run the continuous study first to populate its work directory and keep the association NPZ archives for historical comparisons. In this directory run

    python checks.py
    python research.py
    python audit_discovery.py

To repeat calibration, run prepare.py in ../continuous and research.py fit in a separate copy of this directory without freeze.sha256. The audit was added after the freeze. The console uses sky for pivot and full for joint in paired comparisons. Mission hit vectors in replay.txt follow the table order.

The [complete](simulation.npz), [split](split.npz) and [Apollo](apollo.npz) archives include sorted observation indices, raw links, station logits, partitions, pose corrections and withheld errors. Joint candidate probabilities precede the last pose update. Each label is a representative observation index. Point rows follow sorted non-singleton labels.
