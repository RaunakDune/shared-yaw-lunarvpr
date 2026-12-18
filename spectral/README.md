# Reconstructing and matching lunar horizons

The primary spectral matcher identified **11 of 52 Apollo panoramas** using all 1,184 photographs. Pooling the individual dense scores recovered **46 of 52**. The spectral model corrected none of the six pooling errors and lost 35 previously correct decisions. We would keep per-frame geometry for station retrieval.

[Freeze before Apollo registration](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/ddb0e89) · [Plan](plan.md) · [Fits](fit.json) · [All-frame decisions](all.csv) · [Twelve-frame decisions](twelve.csv)

## Frozen comparison

Each known sweep supplies one decision among nine stations on Apollo 15 and eleven each on Apollo 16 and 17. The all-frame condition is primary. The twelve-frame condition takes evenly spaced indices, discarding any registration link incident to an excluded photograph. The other methods see the same frames. The Apollo groups have been used in earlier work. Parameters were fitted exclusively on simulation.

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | All /52 | Twelve frames /52 |
|---|---:|---:|---:|---:|---:|
| Fourier magnitude | 1 | 2 | 4 | 7 | 8 |
| Bispectrum | 5 | 0 | 4 | 9 | 3 |
| Phase-only correlation | 3 | 2 | 3 | 8 | 5 |
| Masked multiscale correlation | 0 | 3 | 8 | 11 | 10 |
| Mirrored control | 2 | 2 | 5 | 9 | 10 |
| Largest component only | 0 | 4 | 8 | 12 | 10 |
| Per-frame horizon vector | 12 | 6 | 17 | 35 | 34 |
| Per-frame skyline geometry | 10 | 12 | 20 | 42 | 42 |
| Best-light dense pooling | 11 | 14 | 21 | 46 | 45 |
| Independent marginalization | 11 | 14 | 20 | 45 | 47 |
| Equal-weight spectral and dense logits | 11 | 14 | 21 | 46 | 44 |

The primary difference from dense pooling was −67.31 percentage points (95% interval −79.59 to −54.72). Against the earlier 384-component horizon descriptor the difference was −46.15 points (−60.00 to −32.69). Against the mirrored control the difference was +3.85 points (−8.16 to +16.36). Intervals use 20,000 paired station resamples within missions. Secondary comparisons are exploratory. Tied winners count as misses.

| Probability score, all frames | Log loss | Brier | Ten-bin ECE |
|---|---:|---:|---:|
| Spectral | 2.186 | 0.860 | 0.134 |
| Dense pooling | 0.782 | 0.199 | 0.081 |
| Fusion | 0.557 | 0.206 | 0.086 |
| Dense pooling with logits halved, diagnostic | 0.562 | 0.201 | 0.080 |

Fusion halves the contribution of the original pooling logits. A post-freeze temperature control removed the spectral term but kept that halving. It reproduced most of the log loss improvement. Fusion minus this control was −0.0054 (−0.0430 to +0.0338). No additional parameters were refitted.

## Why connectivity alone was insufficient

![Observed horizon and DEM examples](examples.svg)

The figure takes the first sweep in each mission's group order. The orange trace is the true station's terrain profile shifted to the strongest spectral alignment for diagnosis. The matcher itself searches every station. Each measured trace uses a local camera-derived reference plane. Its vertical origin may differ from the map's physical horizon.

| Mission | Entire sweep connected | Median elevation residual | Median absolute error after subtracting sweep bias |
|---|---:|---:|---:|
| 15 | 12/14 | +10.03° | 3.21° |
| 16 | 12/16 | +9.42° | 1.46° |
| 17 | 15/22 | +5.75° | 2.87° |

These post-freeze residuals use the largest component of each sweep and its supported bins. Subtracting a constant would have little effect on the bandpass score. The remaining mismatch may reflect camera translation, relative rotation drift, foreground obstructions, incomplete arcs or a poor estimate of vertical. The experiment does not isolate those causes. The largest component covered a median 91% of bearing bins with all photographs and 54% with twelve. Only 11 of 52 twelve-view subsets were fully connected.

## Reconstruction and recognition

1. Extract SIFT features and square-root normalize descriptors. Test pairs within three indices in cyclic acquisition order. Convert matched pixels to unit pinhole rays, reject near-stationary matches and estimate a relative rotation by two-ray consensus and orthogonal least squares. Accept links with at least four inliers and adequate angular spread.
2. Initialize each connected component with a maximum-weight spanning tree and refine rotations by robust matrix averaging. Estimate an up axis with a robust small-circle fit to the observed horizon rays and a weak camera-up prior. No DEM or station label enters this stage.
3. Accumulate elevations at 0.5° intervals and retain a support mask. The magnitude, bispectrum and phase-only controls use a periodic linear fill. The primary matcher normalizes smoothing by observed coverage and scores only supported bins. Differences of circular Gaussians at 0.65°, 2.5°, 9° and 30° give three bands. Bounded responses reduce the influence of high-contrast obstructions.
4. Use FFT correlations to compare each band to the candidate terrain, normalizing by signal energy over the same angular support. Average the three scores at each yaw before maximizing. Each disconnected component has its own unknown yaw. Combine scores by the number of supported bins.

A horizontal circular shift changes Fourier phase but preserves magnitude. Third-order products of coefficients at frequencies $i,j$ and the conjugate at $i+j$ also cancel the shift phase. The correlation scores retain shape by searching all 720 cyclic shifts. Tests verify score invariance under three discrete rotations of each held-out textured reconstruction, with its mask rotated identically. This property concerns yaw on the angular grid. The image registration and vertical-axis fit remain separate sources of error.

## Simulation and calibration

The [previous simulator](../panorama/README.md) drew fine albedo independently per image. Overlapping views often lacked repeatable features. We retained those images as a stress test and added a second simulation track with a random angular texture fixed across each sweep. At a fixed optical center the same ray sees the same terrain point. The added field modulates the rendered grayscale images, including obstructions, so this track is favorable to registration. It cannot validate real-image registration by itself.

We used only the four even textured regions for scalar calibration and the four odd regions for testing. Each split has 48 twelve-frame sweeps. A separate simulation-fit inverse temperature scales each retrieval score. The original dense comparisons reuse the [panorama calibration](../panorama/calibration.json). Scene angles were withheld from recognition.

| Held-out simulation | Fully connected | Primary hits | Horizon vector hits |
|---|---:|---:|---:|
| Stable angular texture | 46/48 | 28/48 | 27/48 |
| Original texture | 0/48 | 8/48 | 27/48 |
| Original texture with known rotations | 48/48 by construction | 26/48 | 27/48 |

Across 525 registered non-root cameras on the textured track, median relative rotation error was 0.041° and the 90th percentile was 0.107°. The true-rotation diagnostic still leaves 22 errors. Even reliable registration does not guarantee a distinctive or accurate recovered profile.

## Reproduction

Run the following in this directory with Python 3.11+ and NumPy.

~~~sh
python study.py
python checks.py
python profiles.py
python diagnostic.py
~~~

The [profile archive](profiles.npz) contains one row per usable component. The index columns are mission, group, component rank and number of frames. Elevation is supplied in degrees on 720 bins with a separate valid mask. Group and station indices in the decision tables follow the [panorama study](../panorama/README.md). A prediction of −1 indicates a tie. The per-mission link archives contain frame pairs, inlier count, median ray residual and a flattened rotation matrix. The study verifies photo-batch hashes against the original dense archives.

For a fresh fit, use a scratch sibling copy without freeze.sha256 and run `python study.py fit`. To recompute image links, follow the earlier dense and panorama Linux setup. Place sweep_links.py and texture.py in a scratch dense/ with pan_sim.py, ms_collect.py, pset0.npz through pset7.npz, earlier evidence archives and the original external imagery and DEMs. Run `python sweep_links.py 0 1 2 3 4 5 6 7`, `python texture.py` and, after freezing, `python sweep_links.py 15 16 17`. Copy the resulting links and texture archives into the scratch spectral folder. Source images and external libraries are outside the manifest.
