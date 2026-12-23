# Scoring and replay

Each query uses the [inverse study's](../inverse/README.md) independent pivot proposals, observer offset, eight frame slots and fiducial masks. The image hash, selected frames and mean usable coverage are checked on extraction. The camera offset with the best pivot score stays fixed for each station. Information from other panoramas never enters a query score.

## Finite nuisance model

One nuisance state applies to all eight photographs at a candidate station. The prior assigns equal mass to 448 joint states.

* Two terrain models supply a regional view and a local view. The regional maps use 80 m spacing on simulation and 50 m on Apollo. The local [NAC grids](../multibase/sources.md) use 2 m at Apollo 15 and 16 and 5 m at Apollo 17. We use the existing synthetic fine-scale map perturbations for the local simulation branch. They are a resolution stress test. The simulated images were rendered from regional terrain.
* Seven rotation corrections include identity and ±0.75° Cayley parameters about each axis.
* Sixteen solar directions span eight azimuths at 45° intervals and elevations of 8° and 28°.
* Two exponents, 0.61 and 1, transform the softened incidence response before cast shadows.

The regional renderer uses the previous first-hit depth atlas and shadow sampling to 6 km. The local renderer keeps hits closer than 95 m and traces shadows to 48 m. Both use the same interior image and depth-edge correlations. The two scales give different spatial support. This mixture does not resolve occlusion jointly across scales or integrate arbitrary DEM errors. The 32 by 32 observations, discrete solar grid and fixed offsets limit physical interpretation.

For station s and hypothesis h, let A(s,h) be the masked alignment score from the earlier study. We use the following aggregation at inverse temperature b.

    F(s) = log[sum_h exp(b A(s,h)) / 448] / b
    z(s) = pivot(s) + w [F(s) − c F_reflected(s)]

The second term compares a rendering to a horizontally flipped observation and mask. It can discount matches explained by image statistics shared across orientations. The station probabilities are softmax(z). This is a generalized Bayesian score. Its underlying correlations are not normalized pixel likelihoods. Reflection subtraction is an empirical control. A high score supported by many hypotheses receives more weight than an equally high isolated maximum.

## Geographic hard negatives

For calibration only, collect the three nearest wrong stations by great-circle distance to the true site. Select the one with the highest pivot logit. For true index y and selected wrong index n, minimize the mean of

    0.5 [−log softmax(z)[y] + log(1 + exp(z[n] − z[y]))].

The comparison fit drops the second loss and minimizes ordinary station log loss. The grid covers b in {4,16,64,256}, c in {0,0.5,1} and w in {0,0.5,1,2,4,8,16,32,64}. The separately fitted maximum uses the same c and w search. No neural network was trained. Hard negatives affect scalar calibration only. Station labels define descriptive pairs after scoring test data. Pair accuracy counts a tie as a miss. It is not a retrieval score over the full station list.

## Reproduction

Run `python -B experiment.py` and `python -B audit.py` here using NumPy. To refit in an unsealed copy run `python -B experiment.py train`. The checked-in sample files contain all alignment values S indexed by query, station, terrain scale, rotation, solar direction, response exponent and reflection. The audit checks the stable log average, verifies the two published baselines and reports paired changes. The config includes positive-only variants in case zero wins.

For fresh extraction first reconstruct the camera files and image archive as described in the [inverse experiment](../inverse/README.md). Run `python -B tiles.py 0 2 4 6` for training and `python -B tiles.py 1 3 5 7` plus `python -B apollo_tiles.py` for validation. Copy work/local*.npz and sample_grid.py to discriminate/ beside inverse/ and dense/ on the archive host. From dense/ use `CUDA_VISIBLE_DEVICES=1 python ../discriminate/sample_grid.py 0 2 4 6` or the corresponding evaluation regions. Bring the sample files back here. GPU extraction used one Joshi GPU.

The initial extraction check found two missing peripheral heights in Apollo 15 tile 4. The [pre-Apollo input repair](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/84c8a5d) copied the adjacent inward values. Both cells lie at least 295 m from the station center. The offset, local hit and shadow ranges sum to at most 203 m. This repair left the frozen scoring code and fitted parameters unchanged.
