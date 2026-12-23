# What the information estimates measure

Each mission or synthetic patch has its own known list of N stations. Draw station S uniformly, then choose one of 72 headings and one of five observer positions independently and uniformly. The latter are the station center and points 15 m north, east, south and west. Average sets of ten consecutive half-degree horizon heights to form 5° bins. For azimuths $a$ relative to the arc start, the measurement model in degrees is

$$X_a = T_{S,k,a}+b+c\cos a+d\sin a+\epsilon_a.$$

The nuisance index $k$ includes heading and position. Independent centered Gaussian variables b, c and d have standard deviations 0.4°, 0.5° and 0.5°. The harmonic terms approximate small tilt. Integrating them gives covariance

$$C_{ij}=\sigma^2\delta_{ij}+0.4^2+0.5^2\cos(a_i-a_j).$$

A common Cholesky transform whitens both data and templates. We sum the Gaussian likelihood over all 360 hypotheses per station before normalizing across stations. Constants common to every station cancel. On the six training regions we minimized true-station log loss over ten values of $\sigma$. The minimum was 1.798 bits at 2° against 1.882 at 1.5° and 1.852 at 3°. This scale absorbs model mismatch, including correlated terrain errors and occlusions. The simulation queries come from a different surface realization with continuous camera displacements, finer yaw sampling and three corrupt segments per arc. They do not follow the matched Gaussian model exactly.

## Information and decision error

For each simulated observation draw, let $p$ be the exact posterior under the matched model. With station-stratified independent samples we estimate

$$I(S;X)=\log_2 N-E[H_2(p)],\qquad P_e^*=E[1-\max_i p_i].$$

$H_2$ denotes entropy in bits. The Bayes error is the minimum among classifiers given only X and this law. The prior is fixed, so these are mutual information estimates with no capacity maximization. Fano's inequality implies $h_2(P_e^*)+P_e^*\log_2(N-1)\ge E[H_2(p)]$, with binary entropy $h_2$. We invert the increasing branch numerically. For lower95 we first subtract $\log_2 N\sqrt{\ln(20)/(2D)}$ from the estimated conditional entropy and clip at zero. This follows from Hoeffding's inequality for D independent bounded terms with equal draws per station. Coverage is one-sided per cell, conditional on the fitted channel. Standard errors use within-station variance. Neither calculation accounts for uncertainty in the channel assumptions.

For each two-station problem restrict the generated observations to those two sources, renormalize the two likelihoods and compute the same expectations with equal priors. Revealing k to the decoder gives the analytic lower bound $E_k[\Phi(-\|C^{-1/2}(T_{i,k}-T_{j,k})\|/2)]$ on pair error. This follows by projecting the two whitened Gaussians onto the line joining their means. Pair ranks are Monte Carlo estimates, with possible near ties.

## Fixed observations

For a decoder q, a separate empirical quantity is the log score gain

$$G=\log_2 N+\frac1N\sum_s\frac1{n_s}\sum_{r=1}^{n_s}\log_2 q(s\mid x_{sr}).$$

In expectation this equals mutual information minus expected posterior KL divergence in bits. A finite sample can give negative gain or overestimate population information. We weight each station equally within mission and report unweighted counts separately. Brier is the sum of squared class probability errors. Ties count as misses.

The image-only decoder uses archived fiducial-masked skyline samples and within-panorama rotations from [the masked study](../marginal/README.md). It estimates the vertical from a robust small-circle fit, selects the component with most supported half-degree samples, and keeps bins with at least three supported samples. It uses the principal covariance submatrix on the observed bins. This ignores the missingness process and error from gravity estimation. Empty profiles receive a uniform prediction. The pivot baseline reuses its original simulation scale and candidate maps, fitting camera motion with masked feature tracks. Centered crops retain only observations in the crop and tracks with at least two remaining observations, after the original track split. Track construction used the full panorama. Fractions measure frame count, with overlap and variable angular span. The crop test does not emulate independent shorter acquisitions.

## Terrain

[Terrain extraction](terrain_bank.py) uses the original NAC windows for synthetic regions with the map branch of the seeded DEM perturbation. Horizons extend to 800 m. The Apollo model uses 2, 2 and 5 m local grids for missions 15, 16 and 17, and a 50 m regional surface from 800 m to 45 km. Four Apollo 15 local windows contain regional infill, with native coverage from 61% to 94% of their 2 km squares. Other windows have full coverage. Coverage of the square is distinct from the fraction of bearings affected. Coarser local models blur with Gaussian SD half the new spacing, resample around each station and recompute eye altitude at 1.6 m above the resulting surface. Far terrain remains fixed. The simulation and Apollo sets have different horizon ranges and candidate layouts. The channel omits errors in map registration, unresolved occluders and film geometry except insofar as its effective noise approximates them.
