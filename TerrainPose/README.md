# Joint station and attitude estimation on Apollo 15

**The combined elevation map identified 113 of 261 real Apollo photographs (43.30%) at their correct station.** This counts every abstention as a miss. The previous three-seed NetVLAD baseline using DESPINA images averaged 20.56%. The practical gain is 22.73 percentage points. The terrain method won at eight of nine stations, with Station 2 the exception.

## Scope and decision rule

The task is closed-set identification among nine known candidate positions in the [Galatea Apollo 15 benchmark](https://github.com/RaunakDune/galatea-lunar-vpr/blob/336aba3ea752fec6cb03dff03dda772742e1a3e3/src/apollo/render_a15.py). Each photo gets a fitted camera attitude and station, plus correspondences to points on the visible terrain. The station coordinates are fixed. The method does not estimate continuous rover position, use the query's measured heading or require any diffusion-generated images. The comparison uses the same processed Apollo images and labels as the previous study. It changes both the map and the algorithm. The solver has access to wider terrain coverage and much finer heading sampling than the image gallery. No training or GPU was required.

| Single-photo method | Correct / 261 | Station Recall@1 |
|---|---:|---:|
| Shared-Yaw with tilt fit, v2 NetVLAD | 35 | 13.41% |
| NetVLAD v1, three-seed mean | 53.67 | 20.56% |
| Local NAC terrain alone | 34 | 13.03% |
| Regional terrain alone | 80 | 30.65% |
| Combined, pitch fixed at −12°, roll fixed at zero | 34 | 13.03% |
| Combined, fitted attitude without final pose penalty | 111 | 42.53% |
| **Combined, fitted attitude** | **113** | **43.30%** |

All terrain rows above use the same strict abstention rule. Removing the final penalty retains weak regularization during fitting. The [plan](Plan.md) specified uniform tie credit when the skyline carried too little evidence. This gives 44.10% overall (113 actual successes plus 19/9 expected successes). I emphasize the conservative 43.30% to avoid treating guesses as actual detections. The usable subset scored 113/242 (46.69%). Equal-weight station recall was 42.91% strict versus 20.39% for NetVLAD. The 141 photos unlisted in the archived DESPINA training and validation manifests scored 56/141 (39.72%) strict versus 21.51%. They still cover previously examined terrain. With Station 2 removed, strict accuracy was 45.09% versus 16.07%.

The paired comparison against NetVLAD uses all 512 sign flips of the nine station differences. Two-sided p was 0.0391 strict or 0.0352 with the planned tie convention, weighted by station sample counts. On unlisted frames alone strict p was 0.1094. These are exploratory checks under sign symmetry with nine groups and multiple comparisons. Neighboring sites share terrain, the benchmark was previously inspected, and this is not an independent mission-level validation.

## Why the map matters

The original 2 m NAC strip is about 5.1 km wide. I added [NASA's combined LOLA and Kaguya SLDEM2015](https://pgda.gsfc.nasa.gov/products/54) using the [PDS 512 pixels per degree tile](https://imbrium.mit.edu/BROWSE/SLDEM2015/TILES/). The regional surface raised the local horizon at 81.4% of bearings, by more than a quarter degree at 71.4%. The median winning range across all map bearings was 19.8 km. This explains why a narrow high-resolution strip can be inadequate for this task. The map comparison also changes resolution and elevation errors, so it cannot isolate extent alone.

For each candidate station and bearing at 0.1° spacing, trace the terrain and retain the highest elevation angle and its corresponding range and elevation. For a surface point of height h at arc distance r, set γ = r/R for lunar radius R = 1,737,400 m. The elevation is

$$
H = \operatorname{atan2}((R+h)\cos\gamma-(R+h_0+1.6), (R+h)\sin\gamma).
$$

Use the local terrain out to 22 km where covered, and the regional surface from 500 m to 45 km. Take the upper envelope. Regional-only uses its own ground height and starts at 60 m. Local sampling approximates a tangent plane for map indexing. Regional indexing uses great-circle destinations. The two surfaces were not vertically coregistered beyond their common nominal datum. Boundary truncation, station coordinate errors and terrain too small for either raster remain limitations.

## Camera and correspondence fit

The image detector follows a dark-to-bright boundary with a local contrast check. It reduces the middle 480 columns of each 512-pixel scan to 96 weighted samples. Below 0.1 mean confidence, the image is marked as an abstention. This is a detector decision, not a manual sky annotation.

At each trial station and yaw (0.5° steps across 360°), rotate the pinhole rays in roll and pitch. Their new bearings index the candidate's visible terrain. Refit pitch and roll against angular elevation residuals, updating the correspondences on each of five iterations. The local regression holds matched elevations fixed during each update. This approximates the nonlinear problem and need not reach a global optimum.

For residual e in degrees, define K(e,s) = 1/(1+(e/s)²). The pose score uses 32 times a weighted sum of 75% height agreement and 25% shape agreement. Height agreement averages 0.65 K(e,0.25) + 0.35 K(e,0.8). Shape uses K on the difference of residuals four samples apart at scale 0.2. Subtract half the squared standardized pitch and roll deviations from −12° and 0°, using widths of 9° and 6°. The top pose determines the station. The model has no prior on absolute yaw. The [pose table](results/poses.csv) gives estimates. The correspondence archive stores nearest-bin map points before smoothing, so its residuals may differ slightly from the interpolated fit.

## Panoramas and failure cases

The separate 14-panorama evaluation uses known sweep grouping and acquisition order. Adjacent photographs supplied 243 of 247 relative turns with at least six consistent SIFT matches. A dynamic program selects a heading per frame under a common station, with a truncated quadratic penalty for disagreement with those turns. A simpler control averages each frame's best heading score at each station. For both, scores are standardized per photo and geometric scores are downweighted on weak boundaries. The image baselines interpolate their 12 heading scores onto the finer grid.

Both geometric approaches identified **10/14 panoramas (71.43%)** and made exactly the same station choices. NetVLAD averaged 3/14 for either approach. The heading links did not improve station recall. All three ALSEP panoramas were assigned to the lunar module. Station 10 was assigned to Station 9a. The [panorama table](results/panoramas.csv) lists every decision. These are multi-image results, separate from single-image accuracy.

## Calibration and validation

At 47°, the post-analysis lens test gave 143/261 (54.79%). At 51° it gave 102/261 (39.08%). The 49° setting follows the nominal reference camera. The 47° setting is a sensitivity finding selected after the main run. Scan cropping and calibration warrant investigation. The next decisive test should calibrate the film scans from fiducial marks independently of station labels and freeze that calibration before evaluating a new mission.

In a geometry self-test, I projected 216 simulated horizons from known poses, added 0.6-pixel Gaussian noise, and recovered 180 correct stations among 210 usable views. Conditional on success, median absolute yaw, pitch and roll errors were 0.111°, 0.007° and 0.043°. The test reuses the same terrain model and validates numerical consistency only. On 214 usable adjacent real-image pairs, single-photo yaw changes differed from approximate SIFT displacements by a median 3.13°. That is a consistency check. Absolute Apollo attitude error remains unknown.

[Reproduction](Reproduce.md) · [Strict control scores](results/controls.csv) · [Full metrics](results/summary.csv) · [Paired checks](results/paired.csv) · [Station counts](results/photo_by_station.csv) · [Sweep poses](results/sweep_poses.csv)

