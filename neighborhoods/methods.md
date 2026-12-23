# Benchmark construction and replay

## Geography

We acquired twelve 3.1 km square windows from the [LROC NAC DTM archive](https://data.lroc.im-ldi.com/lroc/rdr_product_select?commit=Search&filter%5Bprefix%5D%5B%5D=NAC_DTM&per_page=10&show_thumbs=0). [Source records](sources.csv) list the original PDS GeoTIFF URLs, center pixels, coordinates, native sampling and SHA-256 of each extracted height array. The archive supplies measured terrain. We generated all benchmark views. The calibration and test windows have different source products and are at least 736 km apart to the nearest km, center to center. The nearest Apollo candidate to any calibration center is 531 km away.

Each window contains a randomly rotated Cartesian product of eastings (−440, −360, −100, 440) and northings (−340, −140, 340) in nominal projected meters. The distances range from 80 to about 1,112 m. Projection scale varies slightly by latitude. There are two sweeps per site. We independently jitter the query location by up to 15 m per axis. The candidate locations stay fixed. The two views of a station share terrain, and every region shares a grid design. They are correlated observations. This layout represents selected geographic distances and does not reproduce Apollo's full station distribution.

## Observation model

Independently perturb the same source terrain for the map and query using three spatially correlated Gaussian fields. Smoothing widths are 12, 60 and 180 m with elevation standard deviations of 0.18, 0.55 and 1 m. Each panorama has eight perspective views with headings roughly 30° apart, varying roll and pitch. Light azimuth is uniform. Each station receives a low Sun sweep (6–14°) and a higher Sun sweep (20–34°). The simulator renders at 64 × 64, with randomized reflectance response, multiplicative noise and a hard shadow test out to 220 m. Interior measurements are reduced to 32 × 32 and exclude reseau locations and sky. An initial calibration-only trial eroded the mask twice, removing all alignment information. We corrected it, regenerated calibration data, and checked for nonconstant scores in every panorama before fitting.

The synthetic baseline uses a separate, noisy gravity-aligned skyline profile generated from query topography out to 800 m. We add bias, noise and three corrupted intervals. A robust search compares a 240° arc with each map skyline at 720 headings. The simulation supplies approximate camera pitch, roll and relative headings with Gaussian errors. The inferred heading shift is specific to each candidate. The skyline sensor is simulated directly, without extracting the contour from the 32 × 32 interior measurements. The benchmark therefore measures recognition given approximate relative poses and a horizon observation.

Apollo uses the original [masked pivot proposals](../inverse/README.md) and the local branch of the [archived rendering grid](../discriminate/methods.md). These use the same interior scoring routine as simulation. Each candidate yields 224 alignments and their reflected-image controls (seven attitude perturbations, sixteen Sun directions and two response exponents). The local renderer evaluates hits closer than 95 m and traces shadows out to 48 m. It shares a rendering implementation with the synthetic query branch, while the two have different lighting, noise and terrain realizations. The real-data baseline uses within-panorama tracks and a wider terrain map. Only the fitted appearance correction transfers across baselines. No Apollo observations enter training.

## Pair discrimination

Let U be baseline station logits. Fit the synthetic baseline scale by minimum station log loss. For each candidate compute F(b), the log average of exp(b × alignment) divided by b. Use the mean at b = 0. The six features are 10 F(0), 20 [F(16) − F(0)] and 20 [F(64) − F(16)] for both ordinary and reflected observations.

For candidates i and j in distance band k define

    A_ij = θ_k · (features_i − features_j).

Fit a logistic model for each true-versus-rival margin U_i − U_j + A_ij. Weights before normalization are 0.1 + exp(−max(0, U_i − U_j)/2). Normalize to equal total weight for each distance band within each region. Train on all ordered true-rival examples, minimizing weighted logistic loss plus λ ||θ||² / 2 by damped Newton steps. Leave out one entire training region at a time to choose λ using full-list station log loss. Each fold refits the synthetic sky scale. The shared control uses one coefficient vector on the same weighted examples. Both selected λ = 0.3 and the final sky coefficient was 16.

For a new query use only the candidate coordinates to choose the band. Set A_ij = 0 beyond 1,200 m. With p = softmax(U), use the corrected scores

    z_i = U_i + Σ_j p_j A_ij.

This is the centered weighted least-squares projection of antisymmetric pair corrections onto station scores. Minimizing Σ_ij p_i p_j (δ_i − δ_j − A_ij)² with Σ_i p_i δ_i = 0 gives δ_i = Σ_j p_j A_ij. The audit checks the normal equations. Even when a distant pair receives no direct term, its final margin can change through other stations. The reversed control exchanges the nearest and farthest coefficient vectors. The mirror control swaps the two image orientations.

## Replay

Run `python -B fit.py`, `python -B audit.py` and `python -B diagnose.py` here with NumPy. To repeat calibration run `python -B fit.py train` in a separate copy without freeze.sha256. The block archives contain terrain provenance, candidate and query positions, camera poses, Sun directions, 8-bit image previews, masks, skyline observations and the full score grid. Alignment uses floating-point images before preview quantization.

To regenerate terrain, pass the site identifiers in sources.csv as arguments to fetch.py with requests, Rasterio and pyproj. Use the Linux layout from [the previous study](../discriminate/methods.md) with PyTorch, OpenCV and the existing dense, inverse and discriminate directories. From dense/ run `python ../neighborhoods/generate.py 0 1 3 5 7 9` for calibration and `python ../neighborhoods/generate.py 2 4 6 8 10 11` for test. For the exploratory diagnostic, run `python ../neighborhoods/oracle.py 2 4 6 8 10 11` after generation. A single GPU suffices. Floating-point behavior can vary between devices.
