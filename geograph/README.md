# Geographic pose graphs for Apollo panoramas

**Later correction.** This study used a focal length that was about 6% too short for most photographs. With the [measured value](../measured_focal/README.md) this graph, one pass and independent pivot localization each identify 49/52, and the skyline score alone identifies 48/52. These totals no longer show a benefit of cross-panorama matches.

**The frozen graph identified 49 of 52 panoramas. Independent pivot localization got 46. One pass over the same links got 50.** The observations support the value of cross-panorama matches. They provide little evidence that repeatedly propagating station beliefs improves recognition.

[Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/fd0a0b4) · [Protocol](plan.md) · [Calibration](config.json) · [Apollo decisions](apollo.csv) · [Complete simulation](simulation.csv) · [Split simulation](split.csv)

## Frozen comparison

Each entry is a count of correct station decisions. Probability scores are for Apollo. Lower log loss, multiclass Brier score and ten-bin expected calibration error (ECE) are better.

| Method | Sim /48 | Split /96 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE | Correct above 90% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot | 47 | 85 | 11 | 15 | 20 | 46 | .614 | .153 | .060 | 34/34 |
| No rotation links | 46 | 76 | 11 | 16 | 20 | 47 | .675 | .170 | .085 | 30/32 |
| Directions at infinity | 47 | 77 | 13 | 15 | 19 | 47 | .471 | .131 | .032 | 38/38 |
| Arithmetic mean of projections | 48 | 91 | 13 | 15 | 21 | 49 | .491 | .092 | .070 | 38/38 |
| One message pass | 48 | 89 | 13 | 16 | 21 | 50 | .495 | .101 | .080 | 36/36 |
| Shuffled links | 46 | 76 | 10 | 12 | 19 | 41 | 1.738 | .352 | .162 | 30/36 |
| Full graph | 48 | 89 | 13 | 15 | 21 | 49 | .481 | .090 | .041 | 37/37 |

The graph corrected four pivot mistakes and introduced one. It also changed one wrong answer to another wrong answer. Resampling stations 20,000 times within missions gave paired 95% ranges of −2.04 to +13.46 percentage points for accuracy, −.285 to −.015 for log loss and −.142 to +.005 for Brier. These are descriptive intervals. Linked stations share evidence, and there are only three mission graphs. The observed hit-rate gain remains uncertain. The one-pass control was specified before scoring, but selecting it as the preferred model using these results would require new validation.

## Which links mattered?

Across the missions there were 18, 22 and 43 unique panorama links. Seven isolated nodes retained their original beliefs. Just 14 of 83 links joined the same labeled site. An exploratory label-based split retained 47 hits using only same-site links and 49 using only different-site links. Neither oracle split is a deployable method.

* Apollo 15 recovered one ALSEP sweep and one station 10 sweep. A different ALSEP sweep still matched the lunar module.
* Apollo 16 corrected a station 1 sweep but changed a correct station 2 prediction to station 1. This is the only decision that differs between one pass and the full graph. The estimated station 1 probability was .587.
* Apollo 17 recovered a lunar module sweep. A station 7 sweep still failed.

The [edge deletion audit](edge_changes.csv) reran inference after removing each link in turn. Four of 83 individual deletions changed at least one prediction. Removing the link between Apollo 16 groups 2 and 4 erased both a correction and an introduced error. Group indices are zero-based within each mission.

**Additional checks after the freeze.** Using uniform incoming station and offset beliefs in a single pass produced exactly the same 52 station choices as ordinary one-pass inference. This still uses the partner image's bearings and candidate poses. The test removes the partner's initial preference among those poses. Together with the single-pass result, it suggests that much of the improvement comes from the geometric compatibility of image matches.

The [sampling check](validation.csv) used four independent runs of 100,000 importance samples per mission, with a factorized proposal mixing graph and independent beliefs. The estimated marginal modes agreed with all 52 graph decisions. The largest absolute difference in station probability was .011. Minimum effective sample size per run was 941 on Apollo 16, so this remains a numerical check. For the extra Apollo 16 error the sampled probability was .592, consistent with the message solver. It appears to be a property of the modeled evidence.

## What the graph estimates

Each panorama is a node. Its state is a candidate station, one of five pivot locations (center or 60 m in a cardinal direction), and the rotations and lever arm associated with that candidate by the [pivot solver](../pivot_ba/README.md). Several nodes can occupy the same site. No traversal order, known station labels or one-to-one assignment are supplied. This is finite-state pose inference. The graph changes rotations and positions by selecting a different candidate. It does not continuously adjust camera trajectories.

Let $v_{is}$ be the panorama's skyline and relative-rotation score plus the log offset prior, scaled by the square root of the photograph count. Within a station we use a softmax over offsets. Station mass is proportional to the exponential of the best scaled score times the fitted inverse temperature. Removing all graph edges therefore exactly reproduces independent station probabilities.

For each pair of overlapping sweeps we retain up to 48 image correspondences, sampled once with a fixed seed. Each candidate converts camera rays and centers from its own local east, up and north frame into a common lunar Cartesian system. This matters for distant stations and high latitudes. For each observation we use the [first-intersection terrain model](../metric/README.md) at five conditional depth quantiles. Each sampled 3D point projects into the partner camera using the proposed geographic displacement. We average robust angular similarities and multiply by the terrain-hit probability. The reverse projection uses the other observation's range distribution.

Let $f_t$ and $r_t$ be the directional scores for match $t$. Our pair potential is

$$
\log \psi_{ij}(s_i,s_j)=\lambda\log\left(1+\frac{\mathrm{mean}_t\sqrt{f_t r_t}}{0.04}\right).
$$

The constant limits the effect of poor matches. Reciprocal agreement checks two directed projections. It approximates shared landmark consistency and does not require the two inferred depths to give exactly the same point. Matches are pairwise, with no multi-edge landmark triangulation. All edges act on the same node state. Damped sum-product messages exclude the incoming message from the recipient. We sum the five offset beliefs per station and take the highest marginal probability. On graphs with cycles these marginals are approximate and their joint modes need not maximize the joint score.

## Calibration and data

All parameter selection used simulated regions 0, 2, 4 and 6. The positive weight 4 won at the top of the tested grid, reducing mean log loss from .207 to .066 on complete sweeps and .656 to .353 on split sweeps. A single simulation-fitted unary temperature is shared across all graph controls. The separate no-rotation-link baseline has its own simulation temperature. The protocol and checksums were published before scoring odd regions or any Apollo graph.

Synthetic cross-view points are projected into cameras at geographically distinct sites using perturbed terrain, visibility approximated by a skyline test, image noise, mismatches and false edges. Candidate links favor nearby sites. The split experiment also permits views from the same station to connect. It reuses the complete experiment's scenes in disjoint six-frame halves, so the two test totals should not be pooled. Synthetic correspondences and overlap selection are easier to control than the [archived Apollo image matches](../multibase/sources.md). The true geometry is used to construct synthetic observations only.

Apollo evaluation uses 1,184 photographs, known panorama membership, 31 candidate sites and one graph per mission. The photographs informed previous studies. This is a frozen comparison on a reused benchmark. Cross-panorama methods can use other query photographs from the same mission. They are unsuitable for a strictly single-query comparison.

## Reproduction

Run `python checks.py`, `python evaluate_graph.py`, `python audit.py` and `python validation.py` from this directory with Python 3.11 or newer, NumPy and one BLAS thread. The study verifies the frozen files and reuses the archived image matches, camera tracks, terrain and rotation proposals. The console label sky refers to the no-rotation-link control. To repeat training, use `python evaluate_graph.py fit` in a separate copy without the freeze file.

The NPZ archives contain the initial log scores, pair potentials, edge lists, final beliefs and per-method station scores. Iteration files report the number of passes and maximum message residual. The primary Apollo graphs converged below 1e-9 in 52, 40 and 35 iterations respectively. One-pass inference stops after a single update by design. The small tree test compares every marginal with exhaustive enumeration. The post-freeze audits replay the archived predictions and verify the independent pivot decisions against the previous benchmark.
