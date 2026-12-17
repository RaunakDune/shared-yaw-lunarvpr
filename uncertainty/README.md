# Does uncertainty averaging close the transfer gap?

**No, on these data.** The full model recovered 13 more Apollo stations than the [perspective estimator](../perspective/README.md), but 17 fewer than the [earlier joint solver](../TerrainPose/README.md). Its smaller simulation-to-Apollo gap largely reflects worse simulated retrieval. Accounting for observer position helped within the new model. Calibration was a separate problem.

## Frozen photo results

We [published the model and plan](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/f0f3c6d) before scoring these photos with it. The missions had been examined in earlier studies. Each method picks one station from nine on Apollo 15 or eleven on 16 and 17. All 1,184 photographs count, including ties and abstentions as misses. Inputs follow the [previous protocol](../perspective/protocol.md), including film rectification when available. The solver uses no marker positions. Each frame is evaluated independently.

| Correct first choices | Apollo 15 /261 | Apollo 16 /348 | Apollo 17 /575 | Total |
|---|---:|---:|---:|---:|
| Earlier joint solver | 113 | 93 | 299 | 505 |
| Perspective rotation fit | 114 | 84 | 277 | 475 |
| Peak likelihood at station centre | 110 | 88 | 271 | 469 |
| Peak with attitude prior at centre | 110 | 87 | 279 | 476 |
| Average attitude, fixed 0.16° error | 116 | 79 | 280 | 475 |
| Average attitude and error scale at centre | 111 | 84 | 275 | 470 |
| Average attitude and position, fixed 0.16° error | 115 | 87 | 289 | 491 |
| Best of five positions after averaging attitude and scale | 107 | 95 | 284 | 486 |
| **Full average** | **109** | **94** | **285** | **488** |
| Wider attitude prior, full average | 105 | 93 | 284 | 482 |

The cleanest comparison for attitude and scale is 470 versus 476 at the centre. Averaging over position then added 18 net hits, with 49 gains and 31 losses. Searching five positions and taking the best already reached 486. These data give little evidence of an advantage specific to marginalizing position over maximizing it. The 491-hit variant is an ablation. The primary endpoint remains 488.

Relative to the earlier joint solver the full model gained 66 and lost 83. Two-sided sign flips of paired station totals gave p = 0.359, 1.000 and 0.472 by mission. For position averaging versus centre-only scale averaging the values were 0.844, 0.266 and 0.820. These small station samples do not establish a reliable gain. The full model identified 52/143 and 145/210 on the calibrated subsets of Apollo 16 and 17.

## Synthetic controls

Every row has 216 queries across the same 72 positions in six [lunar regions](../perspective/README.md). Each region has twelve candidate stations. Pairs share geometry, and the four rows are dependent. The new pose draws use seed 17122030. Heading is uniform, pitch is Gaussian with mean −12° and SD 9°, and roll is Gaussian with mean 0° and SD 6°. The continuous displacement uses independent 30 m SD east and north components. Query and map use the same LOLA raster. The simulations contain clean perspective silhouettes without Apollo image clutter.

| Condition | Earlier joint | Perspective | Peak with prior | Centre average | Full average |
|---|---:|---:|---:|---:|---:|
| Original wide rotations | 90 | 166 | 153 | 139 | 139 |
| Same images, references displaced 150 m | 73 | 131 | 123 | 117 | 117 |
| New poses from the camera prior | 134 | 162 | 150 | 140 | 138 |
| Same new poses, displaced observers | 131 | 152 | 145 | 139 | 138 |

The original wide-rotation to Apollo difference fell from 36.7 points for the perspective estimator to 23.1 points for the full model. The full model lost 27 synthetic hits and gained 13 photographic hits. Different candidate sets, camera distributions and terrain preclude treating this difference as a causal domain effect. Matching the pose prior did not reverse the ranking. The initial two-scale pilot got 98/216 on the original test. We added a 0.045° component for clean silhouettes before the photo freeze, so those original synthetic views are development data.

## Model and approximation

For a candidate station $s$, position offset $d$, attitude $R$ and image-wide error scale $\sigma$, take the elevation of the rotated camera ray and subtract it from the map horizon at the rotated bearing. Let this signed angular residual be $e_i$ in degrees. We take every third sample starting at index 1 of 96. For each retained confidence $w_i\geq0.05$ the working observation model is Student t with two degrees of freedom and scale $\sigma/\sqrt{w_i}$. Up to constants shared by all hypotheses for the same photograph,

$$
\log L = \sum_i \left[-\log \sigma-\tfrac32\log\left(1+\frac{w_i e_i^2}{2\sigma^2}\right)\right].
$$

The scale normalization matters when mixing noise levels. With uniform station probabilities the ranking uses

$$
Z_s=\sum_{d,\sigma}p(d)p(\sigma)\frac{1}{K}\sum_{j=1}^K
\int L(s,d,\sigma,\psi_j,p,r)\,\pi(p,r)\,dp\,dr .
$$

- The station centre has probability 1/2. North, east, south and west offsets of 60 m have 1/8 each. This discrete prior has 30 m SD per axis. We recast full horizons including visibility changes. The three Apollo centre profiles reproduced the archived arrays with zero maximum angular discrepancy.
- The error scales are 0.045°, 0.16° and 0.55° with equal mass. A single scale is shared across a frame. This is a proxy for combined terrain and extraction error. It does not model a spatially correlated elevation field, camera intrinsics or sky segmentation explicitly.
- The angle prior is a density in Euler coordinates with uniform yaw and the Gaussian pitch and roll distributions above, restricted to physical angle ranges. The wide diagnostic uses zero means and SDs 30° and 40°. The prior normalization cancels within each station comparison.
- At each of 1,440 headings, a robust plane initializes tilt. Seven reweighted updates use lagged terrain bearings to build a local Gaussian proposal. A 5 × 5 Gauss–Hermite rule integrates pitch and roll with the proposal density divided out. Each node recomputes the full perspective rays and terrain bearings. Peak controls maximize over these same local nodes and scales. They are approximate peaks. A single proposal can miss other modes, especially for the wide prior.
- The coarser 720 × 3 × 3 calculation agreed on 1,162/1,184 Apollo decisions. An independent float64 calculation in check.py reproduced one component per mission to within 0.0002 log units. These checks do not establish exact integration.
- Adjacent contour measurements remain correlated. The normalized station scores are model probabilities under a simplified likelihood. Neither absolute certainty nor open-set recognition follows from normalization.

## Confidence transfer

The frozen model's mean winning probability was 76.0% for 41.2% strict accuracy. Above 90% confidence it was right on 419/445 simulated cases across the four conditions and 405/639 Apollo frames. Even above 99%, only 341/457 Apollo decisions were correct.

After viewing these results we fit a scalar temperature to the station log scores by minimizing negative log likelihood. One fit used all four simulation conditions. Another used only the other two Apollo missions for each evaluation mission. Positive temperatures preserve the station ranking. Probability metrics assign uniform mass to uninformative ties. Expected calibration error (ECE) uses ten equal-width bins and fractional tie credit. Reported log loss is in nats.

| Calibration on Apollo evaluation | Log loss ↓ | Brier ↓ | ECE ↓ | Correct above 90% |
|---|---:|---:|---:|---:|
| Uniform station probabilities | 2.354 | 0.905 | 0.000 | none |
| Raw | 4.511 | 0.872 | 0.342 | 405/639 |
| Simulation temperature 2.91 | 2.129 | 0.729 | 0.183 | 295/353 |
| Other missions, temperatures 8.09–8.31 | 1.665 | 0.672 | 0.033 | 98/100 |

The last result covers 8.4% of the data, with 9/10, 5/5 and 84/85 by mission. It is exploratory and dominated by Apollo 17. At equal coverage, taking the top quarter within each mission by calibrated confidence gave 236/296, compared with 231/296 by the earlier solver's top-two score margin. At half coverage those counts were 384/592 and 375/592. See [all cutoffs](coverage.csv). Temperature scaling cannot improve unconditional top-one accuracy.

A useful next test would hold out whole terrain regions with independently measured camera positions, vary spatially correlated map errors, and compare both accuracy and error at fixed coverage. The present evidence supports testing selective localization. It does not support replacing the earlier joint solver for unconditional Apollo retrieval.

## Reproduce

Run the following in this directory with NumPy. The last script also runs the temperature analysis and rewrites coverage.csv.

~~~sh
python analysis.py
python check.py
python diagnostics.py
python selective.py
~~~

For inference from archived contours and banks, use Linux with a CUDA GPU, PyTorch and NVIDIA NVRTC 12 as packaged with CUDA 12.4 PyTorch. The kernel targets compute capability 6.1. Run python run.py sim matched photo. The photo stage verifies freeze.sha256 before scoring. The arrays store noise, station, position and score-channel axes after the frame axis. Channels are integrated evidence under the two priors, posterior peak and likelihood peak, all in log space up to constants. The values array holds primary scores and coarse holds the numerical control.

For new maps, prepare the [perspective bands](../perspective/README.md), regional SLDEM arrays and [Apollo 15 NAC inputs](../TerrainPose/Reproduce.md) in the original study locations. Use SciPy, OpenCV, rasterio, DESPINA's detector and a Linux fork-based process pool. Run python banks.py sim 15 16 17. Compile ../TerrainPose/solver.cpp as solver.so here, then run python matched.py for the additional views and baselines. Rebuilding compressed archives can change their byte hashes. Keep the checked-in inputs for exact freeze verification.
