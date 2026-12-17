# Shared-yaw matching for lunar place recognition

## What should stay fixed?

Model an image ray as sky or the first visible surface. Its brightness on the surface depends on reflectance, Sun direction, shadow visibility, camera exposure and noise. At fixed pose on static terrain the *geometric* skyline is independent of illumination. Estimating it from a noisy image is still light-dependent. Nearby ground changes rapidly with translation. A single yaw rotation affects both the skyline and the surface.

For a level pinhole camera let $f=160/\tan(35^\circ)$ in pixels and $\alpha=\arctan((u-159.5)/f)$ positive to the right. LunarSim uses world bearing $\psi-\alpha$. For the same world direction,

$$
\psi_q-\alpha_q=\psi_j-\alpha_j
\quad\Rightarrow\quad \alpha_j=\alpha_q-d,\qquad d=\psi_q-\psi_j .
$$

For a ray at row $v$ the tangent of elevation is $(72-v)\cos\alpha/f$. Thus a shift in angle, **not a translation in pixels**, aligns an ideal skyline under pure yaw. With translation this becomes approximate. A lateral displacement $t$ shifts a feature at range $R$ by order $t/R$ radians. That motivates giving near-field bands less weight and testing the separate parallax model.

## Two sources of evidence

For every candidate $j$ evaluate relative yaw from $-28^\circ$ to $+28^\circ$ in half-degree steps. Use a normalized discrete Gaussian prior $\pi(d)\propto \exp[-d^2/(2\cdot11^2)]$, with $d$ in degrees. This approximates the simulator's 10-degree yaw jitter. No measured query heading is used.

**Contour.** In each image column take the first adjacent vertical pair whose 8-bit intensities sum to more than 22. Use the second row if the first intensity is below 10. A missing edge defaults to row zero plus that correction, a limitation in very dark views. Use the row index as a boundary approximation. Interpolate row height onto 140 half-degree bearings. Multiply by $\cos\alpha$ to form the height signal $h=(72-v)\cos\alpha$. For overlap only, let $e=h_q-h_j$, and let $a,b$ be the two height differences across a two-degree interval at corresponding bearings. Set $K_s(x)=1/(1+(x/s)^2)$. The contour energy is

$$
H_j(d)=24\,\mathrm{mean}\left[0.45K_1(e)+0.25K_3(e)+0.15K_1(a-b)+0.15\frac{2ab}{1+a^2+b^2}\right].
$$

The kernels tolerate local occlusion. The last term rewards slopes of the same sign and scale. A pair of flat silhouettes contributes zero to that term.

**Visual bands.** Use final normalized DINOv2 patch tokens before the aggregation head. Average rows within each of four half-open intervals $[3,5),[5,7),[7,10),[10,15)$ of the 15 by 20 grid. Subtract the gallery mean vector at each band and column from each image, including the query. This requires an offline gallery but no coordinates or query batch statistics. Interpolate to 20 uniformly spaced bearings and normalize vectors. For each band compute mean cosine over overlapping columns at 17 shifts spaced by 3.5 degrees, then interpolate the scores to the contour grid. Let these curves be $B_{ij}(d)$. Define

$$
G_j(d)=10B_{1j}(d)+10B_{2j}(d)+6B_{3j}(d)+4B_{4j}(d).
$$

These are approximate depth cues. The first band includes sky, and transformer tokens carry global context. This is not a clean separation of independent sensors. The scales and weights are design choices, not fitted sensor variances.

## Rank by the evidence for one rotation

Define $M(F)=\log\sum_d\pi(d)\exp F(d)$. The proposed score is $S_j=M(H_j+G_j)$. Choose the largest score. The independent control is $I_j=M(H_j)+M(G_j)$. The same two curves and priors are used in both rules. Define $p_F(d)=\pi(d)\exp(F(d)-M(F))$. Then exactly

$$
S_j-I_j=\log\sum_d \frac{p_{H_j}(d)\,p_{G_j}(d)}{\pi(d)} .
$$

To verify, substitute the two normalized weights, cancel one prior, then factor out $\exp[-M(H_j)-M(G_j)]$. A constant curve gives zero bonus. Disjoint peaks can give a penalty. Agreement at an unlikely yaw can supply stronger evidence than agreement at the most common yaw. This is a log overlap relative to the prior. A probabilistic Bayes factor interpretation would require valid conditional likelihoods and independence assumptions. Here the energies are heuristic and partly correlated, so this is an exact score decomposition only.

**Controls.** The independent rule still shares one yaw between all four visual bands. The fully independent control marginalizes each band separately. The translation control uses a level flat-ground inverse range estimate $\max(0,v-72)/(1.5f)$ at rows 64, 96, 136, 200. It offsets each band by the nearest half degree to $\arctan(t/R)$ for five lateral displacements spanning ±0.75 m. It renormalizes the prior on valid shifts at each displacement and averages evidence over displacements. This tests one restricted motion model. It cannot reconstruct arbitrary relief.

## What might be new?

[Land et al., 2025](https://ntrs.nasa.gov/citations/20250003770) already compare lunar skylines as one-dimensional signals. [Skyline-based azimuth estimation](https://link.springer.com/article/10.1007/s41064-020-00093-1) and [column alignment for panoramic VPR](https://www.nature.com/articles/s41598-025-34473-7) also precede this work. [SALAD](https://openaccess.thecvf.com/content/CVPR2024/papers/Izquierdo_Optimal_Transport_Aggregation_for_Visual_Place_Recognition_CVPR_2024_paper.pdf) supplies the starting vision model used in Galatea. The research proposal is to rank lunar image pairs by the same latent yaw acting on robust contour profiles and position-centered patch bands, with the independent-yaw control isolating the gain from coupling. The search did not establish priority. Neither marginalization nor the overlap identity alone is a novelty claim.

