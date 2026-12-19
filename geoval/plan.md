# Geographic separation and repeated observations

Refit the original reciprocal pose graph on simulation blocks 0, 2, 4 and 6 with the published temperature and edge-weight search. Freeze before replay on odd blocks and Apollo. These data have been studied before. Separate graphs by mission or block throughout. Measure minimum distance between calibration and evaluation station centers on a sphere of radius 1,737,400 m.

Primary comparison on original Apollo inputs is the graph with every other panorama within 1 km of each query removed versus both the full graph and independent pivot. Retain every query, including isolated nodes. Use ground truth only for fold construction and evaluation. Keep all candidate stations and all offsets. Recompute messages on each induced graph from uniform initialization, retaining fixed per-panorama measurements and sampled pair factors. Archived image matching proposals precede the split. This tests access to graph evidence conditional on those proposals. Do not infer independence of image preprocessing or statistical independence of overlapping folds.

Secondary comparisons

* Remove only same-station peers or exclude through 0.5, 2 and 5 km. Compare 100 random removals per query matching the 1 km count.
* Enumerate every one-per-station combination within each mission. Also greedily retain mutually separated stations over 500 random panorama orderings per mission (>1 km). For each panorama average its scores over appearances, then average panoramas equally within station and stations equally overall. Report matched full and pivot controls. Report selection ranges for exhaustive subsets.
* Repeat with film marks masked, using all available masked pair matches. These differ from the earlier masked bundle's training subset. Test complete and split synthetic sweeps separately on odd regions for the exclusion series.

Report top-one, paired gains and losses, log loss, multiclass Brier and isolation. Give descriptive 95% intervals for paired accuracy differences by resampling stations within mission 20,000 times (seed 40821). Do not count resampled observations as independent trials. No claim of equivalence or transfer to a new mission.
