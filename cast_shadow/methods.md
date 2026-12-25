# Shadow geometry and scoring

The task is closed-set panorama recognition with known mission and group membership. We use the existing [fiducial masks](../semantic/collect.py) and [query preparation](../morph_ot/render.py). Each 512-pixel image is inpainted around the 25 estimated grid marks (radius 15 pixels), resampled to 80 square and compared on ground pixels below the extracted skyline with a 16-source-pixel margin. Overlapping mask cells are excluded and the mask is eroded. The station-specific camera orientation comes from the strongest archived skyline fit. Thus even the appearance-only scores depend on the skyline for alignment. Frames below the archived visibility threshold of 0.1 contribute zero evidence.

## Rendering

[First hits](terrain_views.py) use a 0.25 degree azimuth by 0.1 degree elevation table and a 1.6 m eye height. Apollo uses [NAC stereo terrain](../observability/terrain_bank.py) within 800 m and regional 50 m terrain beyond, with the latter also filling holes. Native coverage refers to the whole 2 km square window. Simulated maps have 80 m posting. We trace first hits to 32 km in simulation and 45 km on Apollo.

For a surface point p and horizontal Sun direction u, compare the tangent of solar elevation with the maximum of

    (height(p + r u) - height(p))/r - (p dot u + r/2)/R

over 40 logarithmic samples from one terrain cell to 6 km within the map. R is lunar radius. The second term approximates curvature in the observer tangent frame. Rays from regional hits use the regional grid throughout. Rays from local hits switch to the regional grid outside 800 m. The 24 Sun hypotheses combine 30 degree increments in azimuth with elevations of 8 and 28 degrees. Finite sampling can miss narrow occluders. Unmapped foreground rocks and people cannot cast predicted shadows.

[Image comparison](shadow.py) uses local intensity L = max(0, normal dot Sun)^0.61 and direct visibility V in {0,1}. Two gradient fields encode changes in L and changes in V weighted by smoothed L. The radiance comparison differentiates L times (0.14 + 0.86 V). This reflectance approximation closely resembles the [simulation generator](../semantic/relight.py), which uses perturbed terrain, shifted cameras, texture, exposure changes, occlusion and a separate shadow grid. Simulation therefore favors this model.

Blur each field with a 3 by 3 box before differencing. Normalize derivatives with a soft floor of 0.025 for the photograph and 0.03 for the rendering. For each field sum signed or absolute gradient dot products over valid support, then divide by summed normalized reference magnitudes plus 12. Compare the central pose with weight 1/2 and four camera-axis rotations of plus or minus 0.75 degrees with weight 1/8 each. The displaced control circularly shifts the shadow gradients nine cells horizontally. The reverse control flips only the signed shadow term.

## Fit and test

[Training](study.py) uses 96 sweeps at 24 distinct stations and minimizes joint station and nearest Sun-bin cross entropy with a 0.05 squared weight penalty on standardized features. We use 600 projected gradient steps of size 0.025 and nonnegative coefficients. A separate 96 sweeps at 24 stations select gains by true-station log loss. See [weights and grids](config.json). The primary raw coefficients are 11.218 and 3.251 for signed and absolute local shading, 0.536 and 0 for signed and absolute shadow boundaries.

Sum frame scores for each station and Sun and divide by the square root of panorama size. Apply the calibrated gain, then take the log of the mean exponential over the 24 hypotheses. Add this increment to the calibrated skyline score or, secondarily, the archived [masked bundle](../marginal/README.md). Both primary gains are 1. This is empirical evidence pooling. Correlated frames and shared skyline alignment preclude interpreting these terms as independent likelihoods.

## Replay

From cast_shadow/ with Python 3.11+ and NumPy run `python study.py`, `python audit.py`, then `python diagnostic.py`. The audit refits on simulation, checks the input hashes and group alignment and draws 20,000 station bootstrap replicates stratified by mission. The diagnostic supplies the nearest true simulation Sun bin after the frozen experiment and records paired changes. The released feature archives suffice for replay.

For regeneration on the original Joshi archive, use the existing query files from [morph_ot](../morph_ot/methods.md). Run `python ../cast_shadow/terrain_views.py 0 2 4 6` from dense/, then `python shadow.py 0 2 4 6` from cast_shadow/ on one GPU. Run `python study.py fit` separately to recover the training configuration. Keep the published freeze intact for replay. Generate the test features with the same geometry and rendering commands for regions 1 3 5 7 15 16 17. [Generation hashes](archive.sha256) cover remote grids and queries. Uploaded Python scripts had a final CRLF.
