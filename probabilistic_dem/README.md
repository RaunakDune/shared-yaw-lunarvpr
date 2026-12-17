# Probabilistic DEM rendering with changing horizon points

**Direct rendering did not improve both frozen endpoints.** It lost ten correct stations relative to the nominal visibility model while improving mean log loss. The broader simulation calibration made all three models overconfident on real photographs.

[Pre-photo commit](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/7da4a60) · [Plan](plan.md) · [Temperature fits](temperature.json) · [Coverage table](coverage.csv)

## Apollo retrieval

| Station Recall@1 | Nominal map | Perturbed fixed point | Direct rendering |
|---|---:|---:|---:|
| Apollo 15 | 112/261 | 103/261 | 103/261 |
| Apollo 16 | 102/348 | 95/348 | 95/348 |
| Apollo 17 | 292/575 | 294/575 | 298/575 |
| Pooled | 506/1,184 | 492/1,184 | 496/1,184 |
| Percentage | 42.74% | 41.55% | 41.89% |

The nominal arm reproduced all 1,184 earlier station decisions. Apollo 15 uses nine candidate positions and the other missions use eleven each. All photographs enter the denominator, including ties and rejected contours. Inputs follow the [prior protocol](../perspective/protocol.md).

Direct rendering gained 41 matches and lost 51 against the nominal model. The lunar module stations on Apollo 15 and 16 each lost ten net hits. Against the matched fixed-point control, direct rendering gained 16 and lost 12. Only Apollo 17 contributed to the four-hit net difference. This comparison isolates the change of visible point for station ranking because temperatures preserve ranks.

## Probability quality

| Pooled metric | Nominal | Fixed | Direct |
|---|---:|---:|---:|
| Negative log likelihood, nats ↓ | 1.9483 | 1.8154 | 1.8421 |
| Multiclass Brier score ↓ | 0.7022 | 0.6886 | 0.6905 |
| Expected calibration error ↓ | 15.02% | 13.05% | 13.70% |
| Mean winning probability | 58.36% | 55.12% | 56.10% |
| Correct above 90% | 267/311 | 236/260 | 253/288 |

The direct model improved log loss over nominal on all three missions. Its ten-bin calibration error worsened on Apollo 15 (18.91% to 19.21%) and 16 (14.56% to 15.10%), and improved on 17 (14.38% to 10.96%). At equal coverage the top quarter within each mission gave 245/296 for direct versus 239/296 for nominal. At half coverage the comparison reversed to 385/592 versus 390/592.

The paired station bootstrap resampled whole stations with replacement within each mission 20,000 times. The 95% percentile intervals for direct minus nominal were −3.81 to +1.85 percentage points for accuracy and −0.183 to −0.034 nats for log loss. Against fixed point, the intervals were −0.27 to +1.01 points and +0.009 to +0.045 nats. These are conditional on the selected missions, calibration fits and simulated surfaces. They do not include Monte Carlo uncertainty or adjust for multiple comparisons.

### Did broader ridge distances help calibration?

| Direct model calibration | Simulated fit count | Apollo NLL ↓ | Apollo ECE ↓ |
|---|---:|---:|---:|
| Broad, primary | 288 | 1.8421 | 13.70% |
| Shorter ranges | 144 | 1.7802 | 11.74% |
| Broad, alternate sites | 144 | 1.8323 | 13.42% |

Broader calibration increased direct-model log loss by 0.062 nats relative to the short-range control (station interval +0.045 to +0.080). The degradation appeared on every mission, including Apollo 15. Changing the map blocks also changes the skyline shapes and difficulty. Distance alone is not isolated. The new nominal arm's 15.02% calibration error is worse than the [earlier simulated calibration](../terrain_covariance/README.md) at 5.66%.

A post-run diagnostic applied the direct-model temperature of 3.703 to every arm. Log losses were 1.896, 1.856 and 1.842 respectively. The fixed versus direct ordering therefore depends on calibration. Applying the previous study's nominal simulation temperature of 5.912 to all arms gave 1.678, 1.658 and 1.651. The direct model then had 4.86% ECE. These are sensitivity checks, not replacement endpoints. We fit no temperature to the photographs.

### Stability

The two halves of the direct ensemble agreed on 952/1,184 decisions. The full and coarser angular grids agreed on 1,106. An independent float64 calculation reproduced four GPU log evidence components for one candidate per mission within 0.00013 log units. Numerical correctness of those calculations does not establish integration convergence. The decision sensitivity is large relative to the small net gains against fixed point.

## How often does the winning point move?

| Mission | Any range change | At least 250 m | At least 1 km | Mean direct minus fixed angle |
|---|---:|---:|---:|---:|
| Apollo 15 | 23.00% | 4.85% | 3.01% | 0.0078° |
| Apollo 16 | 24.61% | 7.78% | 4.48% | 0.0113° |
| Apollo 17 | 21.98% | 3.49% | 1.14% | 0.0033° |

The nominal winner frequently moves to a neighbouring sample. Large range changes are less common and the mean angular effect is small. These are model-based calculations across map bearings and do not measure how often an actual Apollo skyline was occluded.

## How the horizon can change

The terrain perturbation is applied before taking the maximum along a ray. For surface draw $b$, write $z_b(x)=z(x)+\epsilon_b(x)$. For observer location $o$, bearing $\theta$, surface distance $d$, radius $R=1{,}737{,}400$ m and point $x$ at distance $d$, use

$$
\alpha_b(d,\theta)=\operatorname{atan2}\left((R+z_b(x))\cos(d/R)-(R+z_b(o)+1.6),\ (R+z_b(x))\sin(d/R)\right).
$$

- **Visibility baseline** uses the unperturbed maximum $H_0(\theta)$.
- **Fixed point** evaluates $\alpha_b(d_0,\theta)$ at the unperturbed winner $d_0$. The original point can move vertically but remains the assigned correspondence.
- **Direct rendering** searches again for $H_b(\theta)=\max_d\alpha_b(d,\theta)$ on each draw. The active terrain point can change. The code checks that this maximum never falls below the perturbed fixed point.

All three integrate the same [hidden foreground visibility chain](../correlated/README.md), camera attitude, five observer positions and three angular error scales. The hidden emission is held at the nominal broad outlier model. Terrain self-occlusion acts through the visible emission. The two perturbation arms use identical fields and observer heights. Only the maximization differs between them. The nominal solver supplies the common adaptive pose proposal, which can miss modes introduced by the new skylines.

We draw eight Gaussian surfaces and their negatives on a local 100 m grid. We smooth white noise with a Gaussian of SD $250/\sqrt{2}$ m and normalize to a vertical SD of 2 m. The same field is sampled bilinearly along rays and at the observer, with a common local origin across the five candidate offsets. The field is a model for unresolved error, not a measured posterior over lunar elevations. Pose integration uses 1,440 headings and 5 × 5 Gauss–Hermite nodes. For each pose we average conditional likelihoods over full skies, not the heights of the individual rays. The 720-heading, 3 × 3 rule and disjoint sets of eight surface draws are numerical checks.

![A simulated ridge switch](switch.svg)

This example was selected for illustration, using the first bearing in one simulated view with at least a 1 km range change and a 0.05° difference between direct and fixed-point results. At bearing 1.1°, the nominal maximum is 0.187° at 560 m. After the perturbation that point subtends −0.010°, while the new maximum is 0.175° at 10.48 km. Thus the original point is wrong by 0.184° even though the change from the nominal skyline is only 0.012°. A serial spherical calculation independently checks the two maxima and the fixed-point elevation. This is one simulated line of sight, not a mission statistic.

## Distance-stratified simulation

We screened terrain at four latitudes on the [LOLA strips](../perspective/README.md) with a 3° longitude grid. We selected blocks near target median ranges of 20, 10, 5 and 2 km, penalizing an 85th percentile beyond 29 km. The screening uses coarse range steps and five positions. Final statistics use all 12 stations in each block. No retrieval outcome enters block selection. Calibration uses the eastern half of the 0–360° longitude convention (0–180° E) and evaluation uses the remaining half.

| Latitude | Calibration longitude | Median range | Held-out longitude | Median range |
|---|---:|---:|---:|---:|
| 8° N | 96° E | 15.68 km | 282° E | 15.68 km |
| 32° N | 51° E | 9.28 km | 219° E | 6.88 km |
| 35° S | 129° E | 2.72 km | 306° E | 6.24 km |
| 86° N | 96° E | 1.68 km | 264° E | 1.04 km |

The new calibration medians span 1.68–15.68 km versus 2.10–3.60 km in the [previous terrain study](../terrain_covariance/README.md). Median separations between rays 1.5° apart span 83–488 m. Apollo 15 remains beyond that span at about 595 m using the same surface-distance approximation. The middle 80% of calibration poses had median ranges from 0.15 to 20.49 km along the image centre row. Up to 6.21% of nominal bearings in a simulation block reach the last 80 m of the 32 km map range. More distant terrain could change those contours.

Each block has 12 positions randomly selected in an 18 km square with a 2.5 km minimum separation. We draw three orientations per position with uniform yaw, pitch between −22° and +6° and roll between −18° and +18°. Each orientation has an unobstructed and an obstructed image, for 576 simulated examples from 288 distinct poses. The camera offset has independent 30 m SD components. Query surfaces use a fresh random field per site with vertical SD between 0.5 and 5 m and length between 120 and 550 m. Query rays use 50 m steps and references 80 m. Both use 0.1° bearings and the same underlying orbital grid. Simulated images are perspective sky masks with optional foreground objects. They do not reproduce lighting, film or human activity.

We fit separate temperatures by minimizing negative log probability over 288 calibration images. Temperatures for nominal, fixed point and direct rendering were 3.463, 3.945 and 3.703. No Apollo images, labels or predictions were used to fit them. The prior pose and visibility settings, contour extraction and film calibration are inherited from earlier work on these missions. The station sets and mission outcomes were already familiar.

| Held-out simulation | Nominal | Fixed point | Direct |
|---|---:|---:|---:|
| Correct /288 | 185 | 183 | 185 |
| Clear /144 | 105 | 102 | 103 |
| Obstructed /144 | 80 | 81 | 82 |
| Mean negative log probability | 1.1372 | 1.1221 | 1.1365 |
| Brier score | 0.4083 | 0.4122 | 0.4100 |
| Ten-bin calibration error | 5.73% | 5.42% | 4.91% |

The two shorter-range calibration blocks alone gave a direct-model temperature of 4.108. An equal-count control with alternate sites across all four blocks gave 3.759. The controls vary geography and terrain as well as distance. Temperatures change confidence but preserve the top station.

## Reproduction

The repository contains the frozen calibration, codes, station-level evidence arrays, simulated query contours, nominal range profiles, change statistics and small map samples for CPU verification. To reproduce the tables from this directory, run the following with Python and NumPy.

~~~sh
python report.py
python diagnostics.py
python check.py
python diagram.py
~~~

The first command checks the [manifest](freeze.sha256), refits temperatures in memory and compares them with the stored values. The [separate map manifest](maps.sha256) identifies the full terrain banks on the research machine. The historical archives retain compact evidence and profile samples in place of the full bank files. The mean angles in the change statistics are direct minus fixed-point elevations, in degrees. Changes are measured over all bearings, draws and five observer positions with equal weight. The 250 m and 1 km thresholds describe movement along a ray. They do not identify geologically distinct ridges.

For fresh rendering use Linux, GCC, SciPy, OpenCV, rasterio, the [LOLA strips](../perspective/README.md), [Apollo terrain setup](../uncertainty/README.md) and the DESPINA detector import. Follow the existing CUDA setup with PyTorch and NVRTC 12 for inference. From this folder, with one assigned GPU, the stages are

~~~sh
g++ -O3 -march=native -fPIC -shared trace.cpp -o trace.so
python sites.py
python render.py sim 16 17 15
python example.py
python infer.py build 0 1 2 3 4 5 6 7
python infer.py build photo 15 16 17
~~~

Use a separate working copy when rebuilding. The input and output archive hashes depend on the numerical environment and compression. The original run verified both manifests before photo inference. The fit option in report.py is for new studies before freezing. The map files are named block0.npz through block7.npz and photo15.npz through photo17.npz. Each bank contains the nominal profile, 16 direct profiles and 16 corresponding fixed-point profiles per station and offset. The evidence channels are nominal, fixed point, and the first and second halves of the direct ensemble. The halves are combined by averaging likelihoods.

The first implementation calculated the observer radius with higher precision than the archived map builder. The largest discrepancy in the first Apollo 16 check was 0.072°. We restored the original radius rounding for all three arms before freezing. All nominal profiles then agreed with the archived angles to within 0.000001°. No photographs were scored during map construction.
