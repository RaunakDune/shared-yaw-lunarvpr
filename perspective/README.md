# Camera rotation and lunar skyline matching

The perspective solver improved station identification on clean, tilted silhouettes. The previous terrain solver performed better overall on Apollo photography. We published the [code, protocol and input hashes](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/5c389fc68518268c46cc9dddda784a4fedfd08ea) after simulation and before running the new estimator on the archived Apollo contours. We knew the earlier mission results.

## Analytical rotation fit

Use right, up and forward camera coordinates. The pinhole ray for pixel $(u_i,v_i)$ is

$$
q_i=\operatorname{normalize}((u_i-c_x)/f,(c_y-v_i)/f,1).
$$

At proposed bearing $a_i$, the map of site $s$ supplies elevation $h_i=H_s(a_i)$ and direction

$$
t_i=(\cos h_i\sin a_i,\ \sin h_i,\ \cos h_i\cos a_i)^\top.
$$

For fixed pairings and nonnegative weights, eliminate **all three** rotation parameters together. Expanding the squared distances gives

$$
\sum_i w_i\|Rq_i-t_i\|^2=2\sum_i w_i-2\,\mathrm{tr}(R^\top C),\qquad C=\sum_i w_i t_i q_i^\top.
$$

With $C=U\Sigma V^\top$ in descending singular value order, let $d=\det(UV^\top)$. The proper rotation and profiled loss are

$$
R_* = U\,\mathrm{diag}(1,1,d)\,V^\top,\qquad L_* = 2\sum_i w_i-2(\sigma_1+\sigma_2+d\sigma_3).
$$

The determinant correction excludes reflections. This is the established [Wahba rotation solution](https://ntrs.nasa.gov/citations/19880063139). The unit test recovers 1,000 arbitrary known rotations from perfect ray pairs. Nearly collinear rays constrain the attitude poorly. A perfectly flat horizon leaves heading unobservable when correspondences are unknown.

### What remains numerical

The true bearings depend on the unknown rotation. We search for candidate correspondences, solve the rotation exactly for each fixed weighted set, then update bearings from the rotated rays. There is no global closed-form solution claimed for the station, correspondences or robust objective.

1. Fit a plane through the camera to weighted rays, using its upward normal to initialize leveling. An image with sky above terrain resolves the sign.
2. Screen 720 heading shifts at each station. Project out the sine and cosine terms of first-order tilt and score residuals with a logarithmic loss. This approximation only selects starts.
3. Retain eight separated starts per station and add offsets of −0.2°, −0.1°, 0°, 0.1° and 0.2°. For each start perform four rotation fits, updating map bearings and reweighting by vertical residual. No pitch or roll bounds are imposed.
4. Let $e_i$ be the elevation of $R q_i$ minus the map elevation at its new bearing, in degrees. Choose the lowest weighted mean of $\log(1+(e_i/0.15)^2)$ using the original confidences. Ties and mean confidence below 0.1 are misses.

The rotation subproblem uses chordal distance. The final score uses vertical angular residuals. These different objectives and the finite search preclude a guarantee of global optimality. Relative to the [previous solver](../TerrainPose/solver.cpp), search, score and priors also changed. That solver already rotates perspective rays.

## Six-region simulation

We chose six terrain blocks, then randomly sampled 12 positions per block in a 20 km square with at least 2.5 km separation. Each query competes against all 12 sites in its block. Coordinates in the archives are latitude and east longitude in degrees. Terrain labels describe the selected regions, with no per-pixel geological classification.

| Center | Median horizon SD | Previous | New | New, 150 m shift |
|---|---:|---:|---:|---:|
| Mare Imbrium, 32° N 343° E | 0.12° | 13/36 | 27/36 | 18/36 |
| Mare Tranquillitatis, 8° N 31° E | 0.34° | 12/36 | 27/36 | 20/36 |
| Farside highlands, 8° N 165° E | 4.53° | 18/36 | 31/36 | 26/36 |
| Farside highlands, 35° S 150° E | 6.73° | 14/36 | 30/36 | 26/36 |
| North polar, 86° N 55° E | 6.86° | 17/36 | 24/36 | 20/36 |
| South polar, 86° S 230° E | 3.47° | 16/36 | 27/36 | 21/36 |
| All | | 90/216 | 166/216 | 131/216 |

SD is the standard deviation over a full 360° horizon, summarized by the median across sites. The shifted control displaces each candidate 150 m in a random direction, with fixed queries. The previous solver scored 73/216 on that control. The earlier additive zero-roll estimator scored 23/216 on the unshifted test.

Each site contributes one view per row below. Yaw is uniform on the full circle. The synthetic front end chooses one of four quarter turns from image brightness alone to put dark sky above terrain, then applies the Apollo contour extractor. All solvers use those same edges. We undo this image rotation for the full orientation error, measured by the angle of the relative rotation.

| Uniform pitch | Uniform roll | Usable contours | Previous | New | New, correct site and rotation within 5° |
|---|---|---:|---:|---:|---:|
| −16° to 10° | ±15° | 69 | 51 | 61 | 60 |
| ±20° | ±180° | 71 | 24 | 63 | 62 |
| ±35° | ±180° | 53 | 15 | 42 | 41 |

All 23 low-confidence views count as failures. The fit accepts arbitrary 3D rotations. A horizon outside the frame cannot constrain a pose. The real-photo run uses existing upright contours and does not validate the synthetic orientation preprocessing on inverted film.

We sampled the [NASA PDS LOLA LDEM 128 raster](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_128.lbl) along spherical great circles, with a 1.6 m observer and 18 km range. Query horizons use 0.05° bearing and 40 m range steps. Candidate profiles use 0.1° and 75 m steps. Both come from the same orbital grid, about 237 m per latitude pixel. Finer sampling interpolates the map. At 512 × 512 pixels and 49° horizontal field of view, each ray is classified as sky or terrain. This controlled geometry test omits illumination, lens distortion, foreground objects, scan defects and diffusion. It does not establish generalization to photographs of those regions.

## Frozen photographs

| Mission | Previous | New | Gained | Lost | Paired station p |
|---|---:|---:|---:|---:|---:|
| Apollo 15 | 113/261 | 114/261 | 14 | 13 | 1.0000 |
| Apollo 16 | 93/348 | 84/348 | 10 | 19 | 0.0938 |
| Apollo 17 | 299/575 | 277/575 | 7 | 29 | 0.0313 |
| Pooled | 505/1,184 | 475/1,184 | 31 | 61 | |

Both solvers use the merged map on Apollo 15 and regional maps on 16 and 17. There are nine candidate sites on 15 and eleven on each later mission. Film calibration replaces the nominal input only where it passed. Within these subsets, the previous and new solvers scored 49 and 46 of 143 on Apollo 16, and 158 and 141 of 210 on Apollo 17. The new matcher uses no fiducial coordinates. The film rectification does. There are no independent attitude labels here.

The p-values exhaustively flip paired hit differences by station within each mission. They are unadjusted and none passes a three-test Bonferroni threshold. The pooled count weights photographs equally across different candidate sets.

After evaluation, we inspected the absolute roll of the winning fits. Apollo 17 successes had a median of 1.60° and failures 5.86°, excluding abstentions. This association is consistent with incorrect alignments absorbing skyline errors as tilt. It cannot tell us the true camera roll or establish a cause. No post hoc correction was applied.

## Reproduction

Run **python evaluate.py** for the saved results and **python diagnostic.py** for the roll comparison. Run **python attitude.py** for the rotation check. NumPy suffices. Run **python apollo.py** to refit all photographs from archived contours. It checks the frozen files first.

For a fresh simulation use Linux with curl, GCC, NumPy, SciPy, OpenCV and the DESPINA detector import used by [calibrate.py](../apollo16/calibrate.py). Run the following from this folder. The download uses byte ranges and stores five latitude bands. The simulation seed is 17122028 and the displacement seed is 17122029.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python download.py
sha256sum -c bands.sha256
g++ -O3 -fopenmp -shared -fPIC ../TerrainPose/solver.cpp -o solver.so
python simulate.py
python bench.py
python offset.py
python evaluate.py
~~~

Each region file contains the map profiles, extracted contours, quarter-turn indices, sampled positions and true poses. The three queries per station are in pose-group order. The corresponding scores file stores station scores, candidate rotations and winning orientation errors. Orientation errors on abstentions are undefined and excluded from the joint success count.
