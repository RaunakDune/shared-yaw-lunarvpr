# Continuous geographic bundle adjustment on lunar panoramas

**Later correction.** This study used a focal length that was about 6% too short for most photographs. With the [measured value](../measured_focal/README.md) the robust bundle still identifies 49/52, and the skyline score alone identifies 48/52.

**Fitting shared landmarks corrected one station decision compared with the matched graph. Moving the cameras added no station corrections.** The clearest gain was in predicting an unseen bearing on Apollo 17. There is no evidence for improved absolute position accuracy.

[Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/9531f85) · [Protocol](plan.md) · [Simulation calibration](config.json) · [Apollo decisions](apollo.csv) · [Held-out errors](bearing_errors.csv) · [Fit summaries](apollo.json)

## Frozen station test

All methods used the same 1,184 Apollo 15–17 photographs and known grouping into 52 panoramas at 31 previously studied stations. Before constructing the graph we withheld a fifth of the cross-panorama tracks by connected component. The [previous study](../geograph/README.md) used all cross-panorama matches. Its 49/52 graph and 50/52 one-pass scores are separate results.

| Method | Sim /48 | Split /96 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot | 47 | 85 | 11 | 15 | 20 | 46 | .614 | .153 | .060 |
| One message pass | 46 | 86 | 12 | 15 | 21 | 48 | .516 | .119 | .027 |
| Matched graph | 46 | 85 | 12 | 15 | 21 | 48 | .505 | .111 | .072 |
| Landmarks, fixed cameras | 46 | 85 | 13 | 15 | 21 | 49 | .488 | .095 | .063 |
| Squared-error bundle | 46 | 85 | 12 | 15 | 21 | 48 | .514 | .118 | .102 |
| Robust bundle | 46 | 85 | 13 | 15 | 21 | 49 | .492 | .099 | .048 |

Probability scores are for Apollo. Both fixed and moving robust models corrected Apollo 15 group 9 from station 9a to station 10. All 52 decisions were identical between those models. The robust moving model got 36/36 decisions above 90% confidence correct, versus 37/37 for the matched graph. Paired station resampling within mission (20,000 replicates) gave descriptive 95% intervals of 0 to +6.25 percentage points for accuracy, −.043 to +.006 for log loss and −.040 to +.005 for Brier versus the graph. Shared observations make the stations dependent. The sample does not justify a general accuracy claim.

## Geometry

Each observation is identified by panorama, photograph and unit bearing. We merge repeated measurements into one track and discard components containing conflicting bearings in one photograph. The Apollo fit retained 3,626 training landmarks with 11,342 observations. Of these landmarks, 896 crossed at least three panoramas. We withheld 907 entire tracks and excluded 52 conflicting components before the split. The archived feature proposals and within-panorama rotation estimates remain shared preprocessing. The split tests prediction conditional on those proposals.

For the held-out test the last observation in each track's stored order is the target. We estimate a new point from the other rays at the fitted poses, comparing a regularized ray intersection and DEM depth proposals. Two-view tracks have only one source ray, so they depend on the depth prior. The target never enters that triangulation. The errors below are pooled medians in degrees **at the same initial station assignments**.

| Test set | Tracks | Fixed poses | Least squares | Robust |
|---|---:|---:|---:|---:|
| All Apollo | 907 | 3.401 | 6.311 | 3.194 |
| At least three views | 278 | .681 | 1.902 | .223 |
| Apollo 15, all | 163 | 13.290 | 11.493 | 12.830 |
| Apollo 16, all | 115 | 39.146 | 39.146 | 39.194 |
| Apollo 17, all | 629 | 1.018 | 3.612 | .569 |

With at least three views, 208/278 errors decreased under robust fitting. Apollo 17 contributed 234 of these tracks, with median error falling from .607° to .186°. Apollo 16 had only ten and its median remained near 25°. In an exploratory subset spanning three or more labeled stations, 103/130 errors decreased. Of these tracks, 117 came from Apollo 17.

After the station decision update we refitted the entire network. Using the same final assignments for both arms gave a pooled median of 2.532° without adjustment and 1.889° with adjustment. The median paired change was only −.052°. This is a comparison of skewed distributions with many gross mismatches. The final fit rejected 2,133/11,342 training observations. Median panorama translations were .008, .002 and .011 m for Apollo 15, 16 and 17. The small shifts show how close the optimizer stayed to the geographic priors. They say nothing about the actual error of a camera location.

## Solver

Every landmark has one unconstrained 3D location $P_j$ in lunar Cartesian coordinates. Each panorama has a continuous translation $T_s$ and each photograph a 3D rotation increment $W_i$. Initial centers include the pivot lever arm. Intrinsics, lever arm and relative center offsets within a sweep remain fixed. For observed world ray $d_{ij}$ and initial camera center $C_i$, let $v=P_j-C_i-T_s$. The squared error is

$$
e^2=\|v/\|v\|-\exp([W_i]_\times)d_{ij}\|^2 +
\left[\frac{0.012\log(\|v\|/r_{50})}{0.8+\log(r_{90}/r_{10})}\right]^2.
$$

The range quantiles come from the [first-hit terrain model](../metric/README.md) at the initial pose. DEM depth is a soft prior. The solver does not recast terrain after every update. The loss uses $e^2/(\sigma^2+e^2)$ with terrain support weights and quadratic pose priors (20 m and .035 rad). Damped block Gauss–Newton steps share a backtracking line search. Halfway through, observations above three robust widths stop contributing to update equations. They remain in the bounded objective used by the line search and final station scoring. The least-squares control uses the same depth and pose priors without the bounded fitting loss or rejection.

We initialize from the graph's marginal winner at its preferred offset and optimize all training points and poses. We then compare the best two station candidates per panorama. Local refits use the same incident tracks, adjusted neighboring poses held fixed, and a common bounded score. Only the odds of the two leading candidates change. A final network fit uses the updated station assignments. This is a local approximation to a mixed discrete and continuous problem. It cannot rescue a true station outside the candidate pair through direct re-ranking.

## Simulation and limits

Even terrain blocks alone selected width .018 and log-odds multiplier 8, reducing mean calibration loss from .428 to .424. We gave equal weight to full and split sweeps. These use the same terrain and should be reported separately. Simulated observations now reuse the same perturbed feature across edges, so these graphs differ from earlier synthetic tests. Repeated features allow wrong associations to contaminate entire tracks.

On odd blocks the graph and both robust controls made exactly the same station choices. Median regional position error on complete sweeps was 35.85 m before adjustment, 35.97 m after robust adjustment and 86.94 m after least squares. The corresponding simulated ray errors were .625°, .601° and 12.992°. The simulated pivot reference uses the source station elevation and simulated horizontal displacement. Apollo has no surveyed camera positions for this test.

The post-freeze simulator audit labels a whole track corrupted if it joins different point identities or contains an artificial false match. On complete sweeps the rejection rule suppressed 657/1,232 observations in corrupted tracks and 412/1,088 in clean tracks. On split sweeps those counts were 2,193/4,425 and 1,904/7,289. These are track-level labels applied to observations. Bad matches survived and valid observations were lost. Median held-out error on complete sweeps was 66.08° before adjustment and 65.82° after. Only 88/207 test tracks were clean, and even these went from 16.97° to 16.88°. The simulation and Apollo observations differ substantially in match quality and viewing geometry.

## Reproduction

Run `python checks.py`, `python study_fit.py`, `python audit_fit.py` and `python labels_check.py` here with Python 3.11 or newer, NumPy and one BLAS thread. The study verifies the frozen files and rebuilds the evaluation caches in work/. The console uses sky for independent pivot. To replay fitting use `python prepare.py` and `python study_fit.py fit` in a separate copy without the freeze file. The audits were added after evaluation.

Each NPZ archive stores the training point estimates, observation arrays, pose corrections, fitted centers, rejection masks, track membership, held-out errors and station scores. The columns of bearing_errors.csv compare fixed and moving cameras before and after station re-ranking. Counts of labeled sites enter only the subsequent audit.
