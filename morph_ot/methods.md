# Terrain representation and transport

## Inputs

Training uses regions 0 and 2 with 24 distinct simulated sites, four solar variants per sweep and 12 frames per sweep. Regions 4 and 6 provide another 24 sites for calibration. These yield 96 correlated training examples and 96 calibration examples. The odd test regions use one of the four variants per region, following the archived masked study. The simulation generator includes observer displacement, terrain noise, albedo, image perturbations, some foreground obstruction and cast shadows. Solar labels supervise only simulated learning and diagnostics.

We verify the archived input pixel hashes, inpaint 15-pixel disks at the 25 estimated film marks in each 512 pixel image and retain the earlier film calibration. Simulation uses the corresponding nominal mask. Photographs and simulated queries are reduced to 80 by 80. We remove sky and mask centers, add a margin below the measured skyline and erode the rendered ground mask. Filters can still span inpainted areas. Invalid skyline frames supply zero evidence. Each station uses the best yaw, pitch and roll from the earlier masked skyline search. We do not use Apollo lighting or station labels for learning.

The [renderer](../dense/terrain.py) uses first-hit terrain rays with curvature. Simulation reference grids have 80 m spacing. Apollo 15 uses a local 2 m overlay with regional infill. The reference renderer used here uses 50 m regional grids on Apollo 16 and 17 even though finer terrain exists in other studies. We store signed 8-bit unit normals at the image grid. For Sun vector s the predicted intensity is

$$
I=19+215\max(0,n^\top s)^{0.61}.
$$

Reference shading includes local incidence and excludes explicit cast shadows. We sample azimuth every 45 degrees at elevations 8 and 28 degrees. Horizontal reflection flips the rendered normal field in image coordinates. No explicit crater identifications or metric roughness estimates are used. The scales below describe apparent texture and shape in image space.

## Morphology

At box-filter widths 3, 7 and 13 pixels compute horizontal and vertical differences and a discrete Laplacian. Summarize them on a 4 by 4 patch lattice. The unsigned channels encode log gradient power relative to the image, normalized absolute Laplacian and the two trace-free structure tensor components. The latter are invariant to intensity contrast reversal. Signed channels use the mean gradient vector and signed Laplacian. Both branches use local and image-wide gradient power to control contrast. The same valid pixel mask is applied to both images. Each cell receives mass proportional to its visible area above a 12% cutoff. These masses are normalized over the common support. Where support is empty the centered evidence is zero.

For each scale and channel group, use squared descriptor distance capped at six. Add a spatial penalty of 0.4 times squared displacement on unit-square patch coordinates. The six nonnegative weights sum to one.

| Filter width | Unsigned weight | Signed weight |
|---|---:|---:|
| 3 | .04348 | .08605 |
| 7 | .06977 | .11108 |
| 13 | .32371 | .36590 |

## Unbalanced optimal transport

Let a be the shared patch masses, C the combined cost and P the nonnegative coupling. We minimize

$$
\langle P,C\rangle + 0.12\,D(P\Vert aa^\top)
+0.3\,D(P\mathbf{1}\Vert a)+0.3\,D(P^\top\mathbf{1}\Vert a),
$$

where generalized KL divergence sums $x\log(x/y)-x+y$. The marginal terms let the optimizer discard incompatible mass. We use 20 generalized Sinkhorn iterations with exponent 0.3/0.42 and differentiate the minimized cost using the fitted coupling as an envelope gradient. The balanced arm enforces the original marginals using 60 iterations. We subtract the transport cost with only the spatial penalty, then negate and center across supported candidates for each frame and light. This subtraction is a support correction, not the Sinkhorn divergence.

On the first 12 calibration frames of block 4, mean transported mass was 0.567 over supported comparisons. A directional finite-difference check gave maximum absolute error 4.03e-7 or less. Against 180 iterations the largest cost discrepancy was below 3e-13 for unbalanced transport and 5.1e-5 for balanced transport. The maximum balanced row discrepancy in L1 was 0.000229. These are batch checks. [Numerical validation](numerics.txt).

## Learning and pooling

Train the six cost logits from zero for eight epochs using Adam at learning rate .09, batch size six sweeps and seed 9162. Centered frame scores are summed and divided by square root of sweep size. Training uses a multiplier of 20, station cross-entropy after integrating solar hypotheses, 0.25 times cross-entropy for the nearest Sun bin at the true simulated station, and 0.02 times the squared logit norm. [Training history](learned.json).

At test time the appearance increment is

$$
\log\left[\frac1{16}\sum_s\exp\left(\frac{w}{\sqrt N}\sum_i E_{ijs}\right)\right].
$$

Thus a single Sun hypothesis explains a panorama at station j. We add this increment to the separately calibrated skyline score. Grid search on simulation selected skyline coefficient 1 and full transport coefficient 4 for fusion or 16 for transport without the skyline score. Controls receive their own calibration as well as a common coefficient of 4. The independent-light control integrates before pooling. The average arm averages light scores directly. See [calibration](config.json) for the complete grids. The empirical logits are not calibrated photometric likelihoods.

## Generation on the original data archive

Use one CUDA device. From dense/ run `python ../morph_ot/render.py 0 2 4 6`. From morph_ot/ run `python patches.py 0 2 4 6`, `python transport.py fit` and `python study.py fit`. Freeze the scripts, weights and calibration. Render 1 3 5 7 15 16 17 from dense/ with the same command pattern, then run `python transport.py test` from morph_ot/. The follow-up uses `python axial_test.py` and `python numerics.py`. The [remote manifest](archive.sha256) includes large cache hashes. The released score archives suffice for local replay. Remote scripts originally uploaded from Windows can have a final CRLF, handled explicitly by the audit.
