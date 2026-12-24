# Local observability calculation

## From bearings to relief

A calibrated camera at $C_i$ sees the unit direction $u_{ij}=(P_j-C_i)/r_{ij}$. In a two-dimensional tangent basis $T_{ij}$, the first derivative with respect to point displacement is

$$
J_{ij}=T_{ij}(I-u_{ij}u_{ij}^\top)/r_{ij}=T_{ij}/r_{ij}.
$$

The center derivative is its negative. A camera rotation contributes a skew-symmetric cross product with the bearing. We linearize at plane intersections given by the first ray and nominal 1.6 m camera height. To handle the measured first ray symmetrically with other observations, eliminate the two horizontal coordinates of each point using the left null space of the stacked horizontal Jacobian. Keep one vertical perturbation per point. This is local linearization with fixed track associations.

If the projected vertical column is $a$, whiten the residual and every column of that track by the covariance $\sigma_b^2 I+\sigma_z^2aa^\top$. Here $\sigma_b$ is single-ray tangent noise and $\sigma_z$ is unresolved vertical scatter. The simulation noise estimates use median absolute deviations scaled for Gaussian noise. They downweight gross simulation errors during fitting but the channel itself assumes Gaussian measurements. This distinction is important for the poor predictive fit.

## Eliminating pose

The resulting model is $y=Ah+Bc+\epsilon$, with unit measurement covariance. Each camera column includes its corresponding prior scale. There are three rotation and three center coordinates per frame plus one radius correction along the fitted pivot. For independent unit Gaussian camera errors the effective information matrix on heights is

$$
F=A^\top(I+BB^\top)^{-1}A
 = A^\top A-A^\top B(I+B^\top B)^{-1}B^\top A.
$$

Known cameras give $A^\top A$. Free cameras give $A^\top(I-BB^+)A$, where the pseudoinverse handles gauge freedom. For a camera singular direction of strength s, its residual precision is 1 for known poses, $1/(1+s^2)$ for constrained poses, and 0 for free poses when s is nonzero. Consequently the matrices are ordered in the positive semidefinite sense. The implementation uses an SVD and discards singular values below the larger of $10^{-11}$ and $10^{-9}$ times the leading singular value.

Two null spaces follow geometrically.

- With coincident centers every point can slide along its bearing. For the retained nonhorizontal rays, horizontal coordinates can absorb any vertical perturbation. Relative camera rotations alone cannot fix range.
- With all poses free, translating every camera and point vertically and rigidly rotating the scene about either horizontal axis preserve bearings. On a plane their vertical components span $1,x,z$. These three fields belong to the null space even at finite baseline. Other null modes can occur from track connectivity and sampling.

The tests give a maximum pure-rotation design norm below $1.1\times10^{-12}$ and a maximum normalized planar null residual below $2\times10^{-13}$. The statements assume no external gravity, camera height or terrain constraint in the free-motion likelihood. They do not preclude orientation or geographic inference from matching a known skyline.

## Relief modes and geographic evidence

For the primary probe, $K_{ij}=0.25^2\exp[-\|x_i-x_j\|^2/(2\ell^2)]$ within each connected camera component and zero between components. The length $\ell$ is twice grid spacing. With $K=LL^\top$, eigenvalues of $L^\top F L$ compare measurement precision to unit prior precision. An eigenvalue of at least one means posterior variance in that whitened mode is at most half its prior value under the assumed Gaussian channel. The Gaussian field information is $\frac12\sum_i\log_2(1+\lambda_i)$. The archived spectrum uses unit RMS so multiply its eigenvalues by squared probe amplitude. The 25 cm scale and threshold are experimental conventions. These bits measure a continuous field; they are not bits of station identity.

Map templates use each candidate's skyline heading and the same estimated horizontal range. Elevation relative to the hypothesized observer's ground height is clipped to plus or minus 1.6 m and missing values use the plane. For fixed template h the Gaussian score relative to the plane is $h^\top A^\top W y-h^\top Fh/2$, with W the effective residual precision. Center-only scores use the nominal offset. Fusion divides by track count and integrates the increment over the five earlier skyline offset weights.

For a fixed offset let H contain one row per station template, M be the candidate count, and P subtract the station mean. A uniform station variable passed through the fixed Gaussian channel has mutual information at most

$$
\min\{\log_2 M,\tfrac12\log_2\det(I+PHFH^\top P/M)\}.
$$

This follows from maximum entropy at fixed covariance. We average the ceilings with the earlier offset prior, supplying the offset to the decoder. Equal-prior binary accuracy for two fixed means with squared distance $D^2=(h_i-h_j)^\top F(h_i-h_j)$ is $\Phi(D/2)$. We report the closest alternative per station. These expressions assume fixed templates and correct noise. Here headings, anchor ranges and tracks depend on the photographs. The expressions describe a conditional surrogate and cannot bound general visual place recognition. The observed score discrepancies in the report demonstrate the gap.
