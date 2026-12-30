# Surface orientation under a known Sun

## Geometry

A unit normal field $n(u,v)$ rendered from the elevation map gives a 3 by 2 Jacobian $J$ of normal changes along the camera image axes. For locally constant albedo and a smooth increasing response $I=f(n^\top s)$ on a lit surface, the image gradient is

$$
\nabla I=f'(n^\top s)J^\top s.
$$

This identity gives two tests. Write $D$ for the observed gradient softly normalized with floor 0.025 in unit intensity. The first test uses the normal tensor $G=J^\top J$ and scores

$$
\frac{2D^\top G D-\|D\|^2\,{\rm tr}(G)}{{\rm tr}(G)+0.015^2}.
$$

When $J$ has rank one, all nonzero projected gradients lie on one image axis, independent of the Sun. The numerator then gives a doubled-angle alignment after scaling. When both singular values are equal the score is zero. The terrain tensor is independent of illumination. Observed texture, cast shadows and rank-two surfaces prevent exact invariance in photographs. This is a test of a rendered orientation field, not recovery of unique 3D normals from a single image.

The second test scores the dot product of $D$ with $J^\top s$ softly normalized with floor 0.012, weighted by the incidence ramp $\mathrm{clip}(n^\top s/0.06,0,1)$. The gradient sign matters. No direct cast visibility map enters either term. Both use 3 and 7 pixel box filters before differencing and a denominator of summed soft reference strength plus 12. The validity mask is eroded to exclude filter footprints crossing invalid pixels. We reuse the [80 pixel masked inputs](../morph_ot/render.py) and [first-hit terrain coordinates](../cast_shadow/terrain_views.py). Apollo uses 2, 2 and 5 m local grids with regional fill. A 9-cell circular shift is a deliberately misregistered control. The opposite and quarter-turn conditions rotate azimuth while holding elevation constant.

For each panorama, sum frame scores divided by the square root of the number of frames. Each model fits nonnegative coefficients to station cross-entropy on standardized scores, with penalty $0.075\|w\|^2$, using 800 projected gradient steps. Two blocks supply 96 training sweeps at 24 stations. A separate 12 stations supply 48 calibration sweeps. Calibration selected a skyline multiplier of 2 and a joint increment multiplier of 4. The previous shadow study used a different calibration set and skyline multiplier. Probabilities should only be compared against the matched baseline here. Even when the skyline score is removed, the camera fit still uses the skyline. [Configuration](config.json).

## Sun direction and timing

[Times](times.csv) match each masked group to the panorama catalog by frame IDs. The catalog SHA-256 is 1bfbf321e39df84c898857096b48fbbcf0407d382366bb6978a8bdb7b2f5a980. We filled five Apollo 15 gaps using the Lunar Surface Journal entries for [Station 6a](https://apollojournals.org/alsj/a15/a15.sta6a.html), [Jim at ALSEP](https://apollojournals.org/alsj/a15/images15.html), [Dave at Station 8](https://apollojournals.org/alsj/a15/a15.sta8.html), [core extraction](https://apollojournals.org/alsj/a15/a15.coreextract.html) and [Station 9](https://apollojournals.org/alsj/a15/a15.sta9.html). Journal anchors may mark discussion or completion of a pan. Some sequences share a timestamp. These are approximate panorama times.

The [Apollo 15](https://nssdc.gsfc.nasa.gov/planetary/lunar/apollo15info.html) and [Apollo 16](https://www.nasa.gov/wp-content/uploads/static/history/SP-4029/Apollo_16a_Summary.htm) clocks start at launch. [Apollo 17's 2 h 40 min adjustment](https://www.nasa.gov/history/50-years-ago-apollo-17-lights-up-the-night-sky-on-its-way-to-the-moon/) gives an effective epoch of 02:53 UTC on 7 December. [Schmitt's first sequence](https://apollojournals.org/alsj/a17/a17.lrvdep.html) is one check of the catalog clock. Each mission uses a single landing-site reference frame for all candidates. No station label, true station coordinate or direct time feature enters the scorer.

[Skyfield DE421](sun.py) computes apparent azimuth clockwise from north and elevation in the lunar mean Earth frame. [Horizons DE441](https://ssd.jpl.nasa.gov/horizons/) independently evaluates all 49 distinct times at the same coordinates. See [differences](ephemeris_error.csv) and [mission event checks](check.csv) against [NASA HLS-PAP-039 Table 3.6-1](https://ntrs.nasa.gov/citations/20230014980). These calculations share timing assumptions and JPL ephemeris heritage. Agreement verifies the astronomical calculation conditional on the supplied time and location. It cannot validate camera timestamps or local shadow visibility. The perturbation controls add or subtract one degree on both axes, a sensitivity test rather than a literal clock shift.

## Polar test

Four new blocks at 86 degrees north (152 and 335 E) and south (60 and 153 E) each contain 12 random locations at least 1.8 km apart. [LOLA LDEM 128](../perspective/README.md) has about 237 m spacing along latitude. The 80 m map grid interpolates those measurements. Nominal solar declination is 1.4 degrees toward the summer pole. We solve for the azimuth at each chosen elevation at the block center, taking opposite east-west branches in the two blocks of each hemisphere. This is a constructed lighting schedule shared across candidates, with no time or location look-up in scoring.

Each station has one 12-frame trajectory repeated under three illuminations. Observer position, perturbed map, camera poses, synthetic texture, noise, exposure and occlusion stay paired. The query renderer traces shadows to 28 km with 64 samples and lunar curvature, subject to map bounds. Shadows retain 4% direct contrast and a small brightness floor. The model omits multiple scattering, finite solar disk, accurate polar photometry, unresolved rocks and instrument-specific low-light response. No permanent-shadow, named landing-site or real polar image claim follows. Skyline extraction and camera pose fitting are repeated per condition. Bootstrap intervals condition on the sampled areas and cannot estimate variation across the entire polar surface.

## Reproduction

With Python 3.11+ and NumPy, run `python horizons.py`, `python study.py`, `python audit.py` and `python diagnose.py` from orientation/. The Horizons check uses the archived replies. The audit refits weights and gains, verifies hashes and checks panorama alignment. Diagnostic and consistency tables are exploratory.

For image regeneration on the original server use the [cast-shadow caches](../cast_shadow/methods.md) and a single GPU. Generate solar.csv and check.csv with sun.py using Skyfield 1.55 and the listed kernel files. From orientation/ run orient.py with 0 2 4, then study.py fit on a separate copy. Use the published configuration for replay. From dense/ with the [solver](../TerrainPose/solver.cpp) compiled as solver.so run ../orientation/run_polar.py 8 9 10 11. The launcher resolves a same-name import by loading semantic/collect.py first. It was added after an initial import failure and leaves the frozen estimator and renderer intact. Run orient.py from orientation/ with 1 3 5 8 9 10 11 15 16 17. See [generation hashes](archive.sha256).
The post-freeze controls run with python control.py and python paired_light.py. Regenerate the common-support archives with common.py on the same test groups as orient.py. Run checks.py on the GPU to inspect the shifted-axis padding artifact and verify the common-support correction.
