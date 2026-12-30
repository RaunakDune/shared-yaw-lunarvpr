# Model and replay

## What the system sees

The candidate set is a single known mission or a single simulated block. The [masked orientation study](../orientation/methods.md) provides per-frame skyline scores and the same axis and signed orientation scores at two scales. It uses one approximate Sun direction per Apollo panorama from the historical clock, verified against JPL Horizons. All 1,184 film frames have the existing fiducial treatment, with 1,108 passing the skyline support threshold. No new photograph labels or outcomes entered training or calibration.

For valid frame i and candidate j, center each score over the station set. Let z be the resulting five-vector. From the 80 by 80 query, [quality.py](quality.py) computes the area fraction of eroded terrain support, its fraction within a brightness band and fractions above two gradient thresholds, all relative to the full image. The frame quality vector q is standardized and clipped. A logistic function r of q represents reliability. This is a learned proxy, with no direct supervision of visibility. It can downweight an entire frame, but cannot identify which particular crater is hidden. Invalid skyline views have r = 0.

## Evidence and action

Let K be the candidate count and p the softmax of w dot z across stations. The mixture for one view is

    L(j) = (1 - r) / K + r p(j).

The uniform component makes an uninformative view neutral. Fit w and the logistic gate jointly by regularized station log loss on valid simulated frames. The mixture responsibility of the informative component is r p(true) / L(true). The code uses 500 gradient steps of size 0.12 with nonnegative standardized station weights. For n acquired frames use a uniform station prior and generalized Bayesian update

    posterior(j) proportional to exp[ gain / sqrt(n) * sum_i log(K L_i(j)) ].

This tempering limits repeated evidence. It is an empirical posterior, since overlapping frames are dependent. The ungated control keeps w and sets r = 1 for valid views. The skyline control uses just the centered skyline score. Calibration chooses a separate gain per decoder by average bit loss on spaced prefixes of lengths two through six.

All methods start at indices 0 and 1. The active policy forecasts the probability of a usable view and a usable, correct station vote at each remaining index. Ridge regression learns these quantities from simulation histories of lengths two to five. Inputs are circular index distances and local weighted averages of previously observed quality, reliability, validity and score concentration. The predicted conditional correct vote probability is the ratio of the two estimates, clipped between chance plus 0.001 and 0.95. The remaining vote mass is spread uniformly over wrong stations. For each index the policy scores the mutual information between station and predicted vote under the current posterior, multiplied by predicted usability and a spacing discount 1 - exp(-d/0.12). Here d is the nearest sampled distance measured in fractions of the circular sequence. Spacing alone maximizes d.

This is retrospective frame selection. It assumes the length and order of the panorama are known. Frame spacing approximates bearing, and the camera does not move between stations. No unselected image quality or pose is used to choose an index. The six-view replay records the whole path. An independent hard stop in the [audit](audit.py) checks the first-crossing decision without allowing later frames.

## Data and stopping

Train on ordinary blocks 0 and 2 and the older polar blocks 8 and 10 (48 stations and 168 sweeps total). Calibrate on 4, 9 and 11 (36 stations and 120 sweeps). Older polar views have Sun elevations of 1, 3 and 5 degrees. The threshold is the lowest grid value satisfying at most 10% empirical error among accepted calibration sweeps with at least two valid frames. At 0.75, 75 of 79 fixes were correct. This is not a statistical guarantee. Thresholds of 0.90 and 0.99 are separate sensitivity runs. At six frames the selective method abstains if no threshold was reached. The compulsory control always attempts a prediction and counts ties as errors.

Test t1, t3 and t5 are ordinary simulation. t15 through t17 are masked Apollo groups ordered by frame ID. The new p8 through p11 denote independent south polar locations distinct from the previous t8 through t11. Centers are at 86 S and longitudes 8, 103, 202 and 303 E. Each block has 12 random stations with at least 1.8 km separation. Each 12-frame trajectory is repeated under three Sun-center elevations. Solar declination is zero at the nominal geometry, alternating east and west branches between blocks. The model uses a shared direction per block and lighting condition.

[Rendering](polar.py) follows the earlier terrain perturbation, observer offset, obstruction, exposure and noise model. For each point, 64 radial samples to 28 km approximate the occulting horizon. A circular solar disk of radius 0.266 degrees gives a partial shadow using the circular segment area above that horizon. Terrain outside the map window is ignored. The LOLA 128 pixels per degree source is interpolated to 80 m spacing. Unresolved rocks, detailed scattering, instrument response, permanently shadowed interiors and site-specific operations remain outside this model. The simulation shares map geometry and photometric assumptions with the matcher.

## Reproduction

From visibility/ run python evaluate.py then python audit.py using Python 3.11+ and NumPy. All score archives needed for this replay are in the repository. The audit checks the simulation refit, provenance, prefix decisions and 20,000 paired station resamples within each area, keeping all repeated lighting conditions together. Intervals condition on the sampled blocks. The wait_six.csv analysis was added after the Apollo replay to separate the effect of early stopping from rejection.

For regeneration on the original server, use the [previous caches](../orientation/methods.md). In visibility/ run quality.py with t0 t2 t4 t8 t9 t10 t11 and fit with policy.py in a separate copy. After locking, run quality.py with t1 t3 t5 t15 t16 t17. From dense/ run ../visibility/run_polar.py 8 9 10 11. From visibility/ run ../orientation/orient.py 8 9 10 11 with one GPU and quality.py p8 p9 p10 p11. See archive.sha256 for the render hashes. Prior study results on Apollo are known. This freeze separates model fitting from this replay and does not create a new independent mission test.

The exploratory lighting control uses the same four blocks, locations, trajectory seeds, elevation and appearance perturbations with solar azimuth A replaced by 360 minus A. This exchanges east and west branches at fixed declination. It recomputes shadowing, imagery, visibility and camera fits. In dense/ run ../visibility/run_reverse.py 8 9 10 11 with an existing visibility/reverse/ directory. From that directory include ../../cast_shadow on PYTHONPATH, run ../../orientation/orient.py 8 9 10 11 and ../quality.py p8 p9 p10 p11. The command for local replay after audit.py is python support.py, followed by python lighting.py and python plot.py. The comparisons reuse all frozen thresholds and weights.
