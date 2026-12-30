# Joint terrain and illumination fitting on lunar panoramas

Fitting the Sun and a small camera rotation improved the image match at the true station. It did little to separate that station from its competitors. The joint model identified 45 of 52 masked Apollo panoramas. The independent pivot baseline identified 46. I would retain the pivot model for station selection.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/e430393) · [Protocol](plan.md) · [Calibration](config.json) · [Metrics](metrics.csv) · [Apollo decisions](apollo.csv) · [Simulation decisions](simulation.csv)

## Frozen results

The last two columns are Apollo probability scores. Lower is better. The rendering-only row drops the pivot logits but still uses pivot-derived poses. All controls except that row include the same pivot baseline.

| Model | Sim /48 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|
| Independent pivot | 47 | 11 | 15 | 20 | 46 | .6884 | .1967 |
| Joint fit | 47 | 11 | 14 | 20 | 45 | .6823 | .1985 |
| Initial rendering | 47 | 11 | 14 | 20 | 45 | .6789 | .1957 |
| Fixed camera, fit Sun | 47 | 11 | 14 | 20 | 45 | .6819 | .1986 |
| No cast shadows | 47 | 11 | 14 | 20 | 45 | .6800 | .1962 |
| Reflected image and mask | 47 | 11 | 15 | 20 | 46 | .6777 | .1950 |
| Rendering score only | 26 | 3 | 3 | 4 | 10 | 2.6128 | .9710 |

The joint model changed only Apollo 16 panorama 8 (zero-based), moving from the correct candidate 3 to candidate 4. The correct station probability fell from .507 to .450. The initial rendering already made this error. With stations weighted equally, accuracy fell from 90.32% to 87.10%. The descriptive 95% paired interval for the difference was −9.68 to 0 percentage points from 20,000 station bootstrap draws within mission. These missions have been examined previously. The small number of changed decisions limits conclusions.

The slight gain in log loss came with a worse Brier score. Even reflecting the photographs horizontally produced a larger log-loss improvement. The experiment gives little evidence that fitting physically consistent lighting improved station confidence.

## Does improving the rendering help recognition?

For each panorama, subtract the highest competing rendering score from the true station's score before adding the pivot logits. Positive values mean that rendering alone selects the true station.

| Diagnostic | Held-out simulation | Apollo |
|---|---:|---:|
| Median improvement in fit at true station | +.01387 | +.01124 |
| Median initial margin | +.00535 | −.04182 |
| Median optimized margin | +.00582 | −.04783 |
| Mean paired change in margin | −.00086 | +.00005 |
| Correct from initial scores alone | 26/48 | 12/52 |
| Correct from optimized scores alone | 26/48 | 10/52 |
| Correct from reflected scores alone | 8/48 | 5/52 |

The margin comparison is exploratory. Optimizing a separate Sun and attitude for each station also helps incorrect candidates. The rendering signal transferred poorly from synthetic images to film. At the true simulated station, median absolute errors were 12.8° in solar azimuth and 6.5° in elevation. Median signed elevation error was −5.9°. We did not use Apollo solar ephemerides for fitting or evaluation.

## Method

Each panorama is independent. The [existing pivot model](../distant/far.py) supplies a camera rotation per frame and the highest scoring of five observer offsets for each candidate. The top offset is fixed. We select eight evenly spaced frames among those with reliable sky edges, repeating indices if necessary. The pivot term uses the full panorama. No cross-panorama correspondences enter the scores.

For Apollo we verified the image hashes against the [masked study](../semantic/methods.md), inpainted 15-pixel disks at the 25 estimated film marks and excluded every 32 × 32 output cell overlapping a disk. The erosion used for interior gradients also excludes adjacent cells. The masks use estimated mark positions. They cannot guarantee that every trace of a mark was removed.

We sampled regional elevation grids at 80 m spacing for simulation and 50 m for Apollo. A curvature-corrected ray sweep gives the first terrain intersection on a 0.25° angular grid. The renderer interpolates log depth and validity at the camera rays. It then samples the terrain normal and height at each intersection. A positive incidence response raised to power 0.61 approximates diffuse shading. Twelve height samples along the Sun direction out to 6 km give a maximum blocking slope. A sigmoid compares that slope to the tangent of solar elevation and attenuates fully shadowed intensity by 86%.

The objective combines normalized correlations of interior brightness (75%) and image gradient magnitude against log-depth discontinuities (25%). The latter captures internal relief boundaries without explicit crater labels. It downweights frames with limited visible terrain. Sun initialization uses 16 unshadowed directions at elevations 8° and 28°. Starting from the best one, ten Adam updates fit shared changes of up to 40° in solar azimuth, 7° in solar elevation and approximately 1° per camera rotation component with a small quadratic penalty. The same rotation acts on all view rays in the panorama. We keep the best penalized iterate, including initialization.

Automatic differentiation passes through ray rotation, interpolated visibility, terrain sampling, normals, shading and the soft shadow test. First-hit indexing is precomputed and the maximum blocking slope is piecewise smooth. This is a local differentiable approximation with fixed terrain and observer position. The regional grids omit fine relief, the 32 × 32 images discard texture, and the renderer lacks a calibrated lunar reflectance law. A synthetic finite-difference check covers yaw and both solar angles away from visibility changes.

## Calibration and replay

The even simulation regions supplied 48 calibration panoramas. A log-loss grid search including zero selected 4 times the joint score added to the pivot logits, and 32 times the score for rendering alone. The odd regions supplied 48 test panoramas. Each region uses one of the [relit conditions](../semantic/relight.py) with azimuth reversal and 8° or 28° Sun across the four regions per split. Synthetic pivot proposals reuse the original simulated track and skyline observations of the same geometry. Interior evidence uses the relit images. Synthetic shading shares an exponent and shadow attenuation with the fitter, which may favor simulation. The 52 real panoramas at 31 stations use the known mission candidate list.

From this directory run `python -B score.py` and `python -B audit.py` with NumPy. These steps verify the freeze, replay saved scores and compare pivot outputs with the previous study. To repeat calibration in a separate copy without freeze.sha256 run `python -B score.py train`. The selected and joint columns coincide because the optimum was positive.

For extraction run `python -B propose.py 0 2 4 6` here with one BLAS thread. Place work/cam*.npz and render.py in inverse/ beside the original Linux dense/, semantic/ and marginal/ archives. From dense/ run `CUDA_VISIBLE_DEVICES=1 python ../inverse/render.py 0 2 4 6` with PyTorch, NumPy, OpenCV, SciPy and the original terrain reader dependencies. Use 1 3 5 7 15 16 17 for evaluation and return fit*.npz here. The optional gradient.py check runs from dense/ the same way. The experiment used one GPU on the original server. Raw regional rasters and scans are external to this replay package.

Each fit archive contains frame indices, mask coverage and a result array indexed by variant (joint, fixed, direct, mirror), panorama, station and field (optimized score, initial score, fitted azimuth, elevation and three rotation parameters in degrees). The prior archives store baseline logits and labels. The simulation and Apollo files preserve all candidate scores.
