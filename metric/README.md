# Can distant terrain resolve the scale of lunar parallax?

**Some cross-panorama estimates moved from metres to kilometres. Station identification stayed at 46/52 and confidence worsened.** Distances between station centers provide only a proxy. We have no surveyed baselines for these photographs.

[Protocol](plan.md) · [Frozen code](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/756559c) · [Calibration](config.json) · [Apollo decisions](apollo.csv) · [Directed pairs](apollo_pairs.csv) · [Simulation](simulation.csv)

## Frozen results

Each of 52 known panoramas receives one station prediction within a known mission. There are 1,184 photographs from 31 previously studied stations. No sweep was removed. The nominally held-out missions have informed earlier model design. The freeze applies to this comparison.

| Model | Sim /48 | A15 /14 | A16 /16 | A17 /22 | Total /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pivot | 47 | 11 | 15 | 20 | 46 | .645 | .154 | .049 |
| No rotation links | 46 | 11 | 16 | 20 | 47 | .701 | .167 | .076 |
| Near range only | 45 | 13 | 15 | 20 | 48 | .585 | .163 | .095 |
| Distant range only | 47 | 11 | 14 | 20 | 45 | .557 | .208 | .084 |
| Static added term | 47 | 11 | 15 | 20 | 46 | .721 | .155 | .046 |
| Circular range shift | 47 | 12 | 13 | 20 | 45 | .785 | .163 | .083 |
| Permuted surface weights | 47 | 11 | 15 | 20 | 46 | .837 | .204 | .102 |
| Joint | 46 | 13 | 13 | 20 | 46 | .817 | .168 | .095 |

Probability scores are for Apollo. Lower is better. The joint result changed four station decisions. Apollo 15 sweeps 4 and 6 moved from the lunar module to the correct ALSEP site. Apollo 16 sweeps 5 and 7 became misses. The first two are repeated observations of one site. Confidence above 90% was correct on 35/37 joint cases versus 36/36 pivot cases. Paired 95% intervals for joint minus pivot were −7.69 to +9.09 percentage points for accuracy, −0.035 to +0.479 for log loss and −0.061 to +0.085 for Brier, resampling stations 20,000 times within missions. The near-only arm had the best Apollo hit count but the weakest held-out synthetic hit count. It was not selected after evaluation.

## How scale enters

With unknown ranges, multiplying camera displacement and all landmark depths by the same positive number preserves predicted bearings. We use the DEM, a 1.6 m camera-height assumption and candidate station coordinates to constrain range. For each station and five observer offsets we construct the running maximum elevation angle $H_k$ along each bearing out to distance $d_k$. For an observed elevation $a$ and logistic CDF $F$, the approximate first intersection mass is

$$
w_k=F((H_k-a)/s)-F((H_{k-1}-a)/s).
$$

The initial cumulative probability is zero. Occluded intervals add no mass. Sky mass beyond the last crossing stays unassigned. The near surface uses 44 horizontal distances from 1.2 to 100 m on [NAC tiles](../multibase/sources.md). The far surface uses 40 upper-envelope samples from 110 m to 45 km on Apollo and 32 km in simulation, with curvature correction, 720 azimuths and regional terrain. Near and regional surfaces use their own local elevation datum. A change in map resolution at the join can introduce an artificial crossing. Range is quantized. The lookup is centered on the pivot rather than the displaced lens.

The [pivot solver](../pivot_ba/README.md) fits relative rotations on four fifths of tracks. For each remaining track choose its largest modeled baseline. With anchor bearing $x$, observed second bearing $y$ in the same frame, horizontal camera directions $h_i,h_j$, trial radius $b$ and slant range $r_k$, predict

$$
u_k=\mathrm{unit}(x+b(h_i-h_j)/r_k).
$$

We sum the first-hit masses times $(1+\|u_k-y\|^2/0.006^2)^{-3/2}$ across ranges, add 0.015 for outliers, then average the log score across tracks. These are robust scores, not calibrated landmark class probabilities. The slant conversion uses the median cosine of elevation over pose candidates. The added term scales with frame count. The solver jointly chooses station, offset and radius (0–0.9 m in 5 cm increments) using the earlier skyline and rotation scores. Rotations remain fixed at each candidate's initial solution. This is discrete joint inference with depth marginalized. It does not recover unrestricted 6-DoF trajectories.

In 17,684 scoring tracks the largest contribution was near in 13,143, distant in 1,489 and outlier in 3,052. These tracks were excluded from the rotation fit but used to infer the station and radius. The radius median was 0.375 m versus 0.471 m in the earlier fit.

## Separate translation test

We reused [316 image pairs](../multibase/README.md) in both directions. This diagnostic never changes a station prediction. Camera rotations from the winning hypotheses put matched rays into local east/up/north axes, approximating both local frames as parallel. A robust fit to the epipolar plane normals estimates the translation axis. A signed search from 0.15 m to 6 km plus zero selects magnitude by reprojection consistency using the source image's terrain range distribution. The matched plane comparator uses the same axis and assumes flat ground. The station separation vector is unavailable to either search. Candidate maps and rotations still depend on the predicted stations.

We reserve a quarter of matches for a comparison against zero translation. The accuracy table includes every attempt, including zero estimates and those failing the reserved test. Positive displacement with positive reserved log-score gain passed on 409/464 different-station attempts, of which 180 were within a factor of two. No distance truth is assigned to the 168 same-station attempts. The two directions share photographs, and many comparisons repeat stations.

| Different labeled sites | Directions | Within factor two, joint | Plane | Median absolute error, joint | Plane |
|---|---:|---:|---:|---:|---:|
| Apollo 15 | 64 | 12 | 6 | 245 m | 239 m |
| Apollo 16 | 82 | 11 | 5 | 1,141 m | 814 m |
| Apollo 17 | 318 | 169 | 20 | 964 m | 2,022 m |
| Total | 464 | 192 | 31 | 747 m | 1,768 m |

On the 21 different-station directions accepted in the previous study, 14 were within a factor of two, versus 2 for the matched plane comparator. These are a diagnostic subset identified in prior work.

**Post-evaluation checks.** Only 68/232 distinct image pairs met the factor-two criterion in both directions. Shuffling paired estimates within missions 5,000 times gave a mean of 133 correct directions (central 95% range 114–152). This is descriptive because of shared observations. Simply measuring the distance between the two predicted station centers gave 402/464 within a factor of two for joint and 406/464 for pivot. The proxy directly rewards correct station labels. No result here demonstrates precise absolute camera position or independent ranging.

## Simulation

Blocks 0, 2, 4 and 6 selected an angular logistic scale of 0.06 rad (the broadest tested) and multiplier 2. Separate temperatures were fitted per control. Joint calibration log loss was .145 versus .205 for pivot. On odd blocks it worsened to .087 versus .061. The near tracks follow the previous procedural relief model. Distant tracks come from rises in independently perturbed query terrain profiles beyond 500 m. We inject mismatches and noise. Synthetic landmarks are separate from the original image pixels. Occlusion after translating the camera is not simulated.

The largest component classified 5,237/6,240 simulated tracks correctly. Among non-rejected tracks, median sweep absolute relative horizontal range error was 36% near and 79% distant (compared to 3D ranges). Median radius error was 5 cm versus 2.3 cm with pivot. The class split is easier than precise ranging.

| Planted camera shift | Eligible /48 | Median fitted | Within factor two, joint | Plane |
|---|---:|---:|---:|---:|
| 0 m | 48 | 0 m | 43 exact zeros | 42 exact zeros |
| 3 m | 48 | 2.0 m | 23 | 9 |
| 200 m | 48 | 137 m | 16 | 4 |
| 1,200 m | 46 | 1,480 m | 18 | 1 |

The simulated test uses near-parallel views with rotation noise and the most overlapping frame, requiring 14 matches. Two 1,200 m pairs lacked support. At 1,200 m the median absolute error was 1,078 m despite a reasonable median prediction.

## Reproduction

Run `python checks.py`, `python study.py` and `python audit.py` here with NumPy, Python 3.11 or newer and one BLAS thread. The script verifies frozen inputs before scoring. The console name sky denotes no rotation links. To replay training, use `python study.py fit` in a separate unsealed copy. The ridgebank extractor runs beside dense/terrain.py on the original Linux archive. The supplied range bank suffices for evaluation. The audit was added after the freeze.
