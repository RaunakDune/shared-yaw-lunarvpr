# Dense correspondence and differentiable terrain rendering

**The dense verifier and its matched skyline control each identified 43/52 fiducial-masked Apollo panoramas.** The verifier gained one correct decision on Apollo 16 and lost one on Apollo 17. The estimated accuracy difference was zero with a 95% station-cluster bootstrap interval from -5.2 to +5.8 percentage points. This study provides little evidence that predicting local geometry improves station recognition over the skyline.

[Protocol](plan.md) | [Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/04bb345) | [Simulation calibration](config.json) | [All decisions](results.csv) | [Summary](summary.csv) | [Paired comparisons](paired.csv)

## Frozen evaluation

The 1,184 masked photographs form 52 known panoramas at 31 stations. Each mission supplies its own candidate stations. These missions appeared in earlier studies. All new network training, selection of score weights and temperature fitting used simulation. The DINOv2 ViT-S/14 backbone retains external pretraining. All methods below use the same three masked skyline pose proposals per image and station.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 | Frames /1,184 | Log loss in bits | Simulated sweeps /48 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Skyline only | 10 | 12 | 21 | 43 | 492 | 1.361 | 41 |
| Raw projected DINOv2 patches | 10 | 12 | 21 | 43 | 493 | 1.357 | 41 |
| Correspondence training | 10 | 12 | 20 | 42 | 485 | 1.359 | 42 |
| Correspondence and geometry | 10 | 12 | 20 | 42 | 489 | 1.344 | 42 |
| Full rendering model | 10 | 13 | 20 | 43 | 491 | 1.340 | 42 |
| Rendering-trained descriptors plus skyline | 10 | 13 | 20 | 43 | 489 | 1.331 | 42 |
| Reflected gallery projection | 10 | 12 | 20 | 42 | 495 | 1.385 | 42 |
| No direct skyline score | 3 | 0 | 3 | 6 | 137 | 3.338 | 12 |

The full model's Brier sum was 0.265 versus 0.273 for skyline alone. Its paired log loss difference had interval -0.099 to +0.063 bits. We resampled stations within mission 20,000 times, preserving groups of panoramas. The variant using just the rendering-trained descriptors and skyline had the lowest calibration loss among the descriptor and field variants. Adding explicit geometry at test time changed no correct/incorrect outcomes. The no-score variant still depends on skyline-derived camera proposals. A one-hit advantage over the reflection control cannot establish precise landmark correspondence.

### Frame inclusion sensitivity

The frozen rule zeros a frame if the maximum skyline score is nonpositive. Of 1,184 frames, 76 had all-zero proposals and two more had nonzero proposals with nonpositive maximum. All 52 sweeps remain in the test and normalization uses the full group length. The [previous experiment](../contrast/README.md) retained the two additional frames for skyline scoring. Restoring them reproduces all previous skyline decisions and losses. It changes one Apollo 17 skyline decision, bringing the total to 42/52. The full dense model stays at 43/52. This [post hoc check](sensitivity.csv) leaves the frozen results unchanged.

The earlier verified DINOv2 CLS and NetVLAD results were 44/52 and 42/52 respectively. They use a different visual matching rule. The matched skyline control is the primary comparison here.

## Training

For each of 48 even-block simulation sites we reuse the [previous rendering archive](../contrast/methods.md) of 24 bearings and four variants, giving 4,608 rendered inputs. The calibration images are separate simulated sweeps at those sites. Odd blocks 1, 3, 5 and 7 are held out. All 256 patch tokens per 224 pixel image are retained. The feature extractor checks that pooling reproduces the prior archive to within 0.002 mean absolute error. The DEM ray tracer generates a visibility flag, normalized log horizontal range log(1+r)/11 and unit normal at each patch center. Normal components are expressed along the bearing tangent, radial direction and vertical.

A two-layer network predicts a 48-dimensional normalized descriptor, 32 opacity logits along the ray and a normalized surface direction. Positive correspondences project each query ray through the known relative camera rotation into the other view of the same station and heading cell. The two patch centers must see terrain and differ by less than 0.045 in normalized log range. Cross-entropy at temperature 0.08 uses the target cell among 256 patches and 64 extra distractors from a different batch entry. Both directions are supervised. The camera center is fixed within a training pair. These are rotational correspondences with a visibility check, not measured translation or triangulation.

### Differentiable renderer

The DEM used to generate targets is fixed. Differentiation runs through the predicted first-return distribution, normals and Lambertian shading. For bin i, opacity alpha, weight w, log-range bin d, unit normal n and Sun vector L,

    w_i = alpha_i product_{j<i}(1-alpha_j)
    visibility = sum_i w_i
    predicted range coordinate = sum_i w_i d_i / max(visibility, 1e-6)
    intensity = visibility (18 + 210 max(n dot L, 0.0001)^0.72) / 255.

The full objective adds visibility binary cross-entropy, three times visible range L1, ten times visible normal cosine error and four times rendering L1 to correspondence loss. Rendering targets use the known DEM normals at the original and opposite solar azimuth. No cast-shadow derivative, photometric Apollo training or camera-position optimization enters this model. The geometry control drops shading loss. The match control uses correspondence loss alone. The same seed, random pairs, 12 epochs, AdamW learning rate 0.001 and weight decay 0.01 are used for each head. [Training trace](training.json)

## Test-time matching

For each archived pose rotate patch rays using the calibrated focal length. Project into the nearest 15 degree gallery heading at pitch -10 degrees. Bilinearly sample the geometry and features for the two gallery Sun directions. Use the higher mean cosine over visible cells. The geometric term averages range and normal agreement with bounded inverse-quadratic penalties and visibility agreement. Only terrain-supported gallery cells enter range, normal and descriptor scores. The reflected control reverses the horizontal sample coordinate at fixed weights.

For the full model, combine twice the skyline score, four times descriptor agreement and once the geometry term. Marginalize the three hypotheses by log-sum-exp, sum across frames, divide by the square root of group size and normalize across stations. We fitted nonzero dense coefficients for the full model and report zero-weight ablations separately. No station labels or neighboring panorama matches enter inference. The bank uses finer near terrain for Apollo 15 than for Apollo 16 or 17.

## What the simulation controls show

Among terrain cells in identical-pose opposite-light gallery pairs, exact patch retrieval on the four odd blocks was 65.0% for raw DINOv2, 88.1% with correspondence training and 87.5% with the full model. On **renders only** at Apollo sites the corresponding values were 57.8%, 80.1% and 78.6%. This control includes position information in the tokens and fixes pose. There is no photographic correspondence ground truth.

On the four held-out simulation regions the equal-region mean normal error (one minus cosine) fell from 0.00536 to 0.00508 with shading supervision. Mean absolute visibility error fell from 0.0235 to 0.0209, while normalized range error rose from 0.0236 to 0.0245. Several geometric quantities improved without a consistent place recognition gain. [Control data](controls.csv)

## Reproduction and checks

Run `python study.py` and `python audit.py` with NumPy and Python 3.11 or later from this directory. These commands use the released score archives, earlier contrast inputs and frozen weights manifest. The audit checks calibration, labels, test counts and the earlier skyline results under the earlier frame rule.

For full regeneration on the original server use the original contrast archive, PyTorch, NumPy, SciPy and OpenCV. From dense/ run `python ../dense_learning/prepare.py 0 2 4 6`. From dense_learning/ run `python train.py`, `python score.py 0 2 4 6` and `python study.py fit`. Freeze before preparing and scoring regions 1 3 5 7 15 16 17. Rebuilding produces new files whose byte hashes may vary. [Archive manifest](archive.sha256)

On the training tensors, checks.py passed finite differences for opacity, conditional depth and radiance. Both trained geometry heads had nonzero gradients through opacity and normals. The maximum identity reprojection error was 2.39e-7 in normalized image coordinates.
