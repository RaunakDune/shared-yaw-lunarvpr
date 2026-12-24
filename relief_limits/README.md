# Which terrain relief can a lunar panorama measure?

**Pure rotation supplies no range information in this bearing model. With unknown poses, a uniform height change or tilt is also indistinguishable from camera motion.** Some curved relief remains locally measurable. Our nominal model grossly overestimated how well those patterns would identify actual stations. The most useful result for planning observations is the strong dependence of stereo separation on target range.

[Protocol](plan.md) | [Freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/96856b2) | [Settings](config.json) | [Interactive local chart](explore.html) | [Station decisions](decisions.csv) | [Stereo sweep](stereo_summary.csv)

## Frozen Apollo results

The observations come from the [masked track archive](../structure/README.md). The experiment uses 1,184 photos in 52 panoramas at 31 candidate stations. We retained 12,977 connected tracks whose first ray intersects the nominal ground plane at a slant range of 2 to 80 m. The median across panoramas of the median track range was 5.46 m. The corresponding fitted camera span was 0.183 m. Both derive from the pivot and ground assumptions. The missions have appeared in previous research.

Table entries are median counts of independent weighted combinations of sampled relief heights with model signal variance at least as large as noise variance. We used a 0.25 m RMS smooth field with correlation length twice the local DEM cell size. The count depends on track density, geometry, noise assumptions and spatial scale. It is neither a landmark count nor a surveyed measurement.

| Camera assumption | Apollo 15 | Apollo 16 | Apollo 17 | All |
|---|---:|---:|---:|---:|
| Fitted poses treated as exact | 26 | 21.5 | 9 | 16 |
| Simulation-derived pose uncertainty | 19.5 | 16.5 | 5 | 11 |
| Free camera motion | 13.5 | 10.5 | 2 | 6 |

Six Apollo 17 panoramas had zero qualifying modes with free cameras. Its 5 m grid implies a different smoothness scale than the 2 m grids on Apollo 15 and 16. Mission differences cannot be attributed to grid spacing alone. With free cameras the median squared signal-to-noise response for a 25 cm peak sinusoid fell from 27.3 at 16 m wavelength to 1.50 at 64 m and 0.17 at 128 m. These probes average phase and azimuth. They do not measure actual lunar terrain amplitudes. [Spectra](spectrum.csv), [wave responses](wavelength.csv) and [panorama results](panoramas.csv).

## Does measurable relief identify a station?

| Method | Apollo 15 /14 | Apollo 16 /16 | Apollo 17 /22 | Total /52 |
|---|---:|---:|---:|---:|
| Masked pivot | 11 | 15 | 20 | 46 |
| Calibrated fusion | 11 | 15 | 20 | 46 |
| Forced fusion with pose uncertainty | 10 | 15 | 20 | 45 |
| Forced fusion with free cameras | 10 | 15 | 20 | 45 |
| Center relief alone with pose uncertainty | 3 | 2 | 3 | 8 |
| Reflected center relief alone | 1 | 1 | 3 | 5 |

Calibration selected zero geographic weight. The tie follows from that choice. Forcing unit weight increased log loss from 0.993 to 1.207 bits. The center-only test uses candidate skyline orientations to place landmarks but omits the skyline score. The comparison is within a known mission. It does not test the earlier cross-panorama robust bundle. On held-out simulation the center-only test identified 7/48 and unit-weight fusion 46/48 against 47/48 for pivot. [All scores](station.csv).

### Why the predicted information is not a performance bound on Apollo

The Gaussian station-information ceiling saturated at the candidate entropy for the median panorama. This gives no useful restriction on accuracy. In a post-freeze check, we selected the closest alternative in modeled signal distance to each true station at the center offset. Under the fitted noise model the mean probability of beating that alternative was 99.2%. In the actual scores the true station won only 23/52 comparisons. Only 7/52 standardized pair residuals lay within 1.96 nominal standard deviations. Even held-out simulation gave 17/48 wins for an 88.1% model prediction, with zero-separation ties counted as failures. This mismatch precedes transfer to film.

Median normalized RMS error for the correct center template was 3.82 on Apollo and 4.05 in simulation, versus a model expectation near one. The flat reference gave 3.63 and 3.91 respectively. The model omits association errors, non-ground structures, nonlinear projection effects and spatially structured terrain errors. The test cannot apportion the discrepancy among them. As a sensitivity check, multiplying the entire effective noise standard deviation by four drops the median 25 cm count from 11 to 1.5 with pose priors and from 6 to zero with free poses. This is an illustrative rescaling, not a fitted correction. [Consistency check](innovation.csv) and [scale sensitivity](sensitivity.csv).

## Controlled translated stereo

We reused simulated points at 48 held-out sites. Each target is centered horizontally in its own parallel stereo rig, at the camera midpoint's original height. Both cameras have 49 degree fields of view. Exact target identity and clear sight lines are assumed. We count field exits, zero baseline and nonpositive disparities as failures. The test perturbs each camera independently using simulation-estimated noise. No Apollo imagery is synthesized or moved.

Percentage recovered within 2 m horizontal range error with perturbed poses is shown below.

| Separation | 2-10 m | 10-20 m | 20-40 m | 40-80 m |
|---|---:|---:|---:|---:|
| 0.25 m | 69.1 | 23.7 | 5.6 | 1.6 |
| 1 m | 86.7 | 71.8 | 23.8 | 5.7 |
| 2 m | 86.8 | 92.5 | 43.7 | 11.9 |
| 4 m | 68.2 | 98.7 | 71.5 | 23.5 |
| 8 m | 11.0 | 99.1 | 92.0 | 44.3 |
| 16 m | 0.0 | 17.4 | 98.7 | 71.5 |

The first tested separations exceeding 90% were 2 m for 10-20 m targets and 8 m for 20-40 m targets. Neither outer band reached 90%. With poses known, 2 m separation recovered 95.2% of 20-40 m targets. Real images can lose additional matches to occlusion, weak texture and lighting. The experiment measures horizontal range, not vertical precision, full DEM recovery or station recognition.

For central rectified stereo at range R, first-order propagation of disparity and baseline length errors gives the approximate separation for one standard deviation of range error equal to cell width c:

    B = R sqrt(2 [R^2 (sigma_ray^2 + sigma_angle^2) + sigma_center^2]) / c.

For c = 2 m and R = 20, 40 and 80 m the values are 1.78, 7.09 and 28.34 m respectively. These are single-target design estimates under independent camera errors. They do not guarantee a 90% hit rate. [Requirements for both grid spacings](requirements.csv).

## Derivation and reproduction

[Geometry, priors and interpretation](math.md). Simulated blocks 0 and 2 supplied 0.001367 rad bearing noise, 0.102 m independent unresolved relief, and the prior camera-motion scales. Blocks 4 and 6 selected the score coefficient. Odd blocks and the three masked missions were reserved for evaluation. The extra consistency and noise-sensitivity checks were run after the freeze.

Run `python replay.py` in relief_limits/ with NumPy 2 and Python 3.11+. This regenerates the experiment from prior ray caches or the archived masked tracks, checks frozen decisions, repeats calibration, and tests the geometric null spaces and matrix identities. Run `python explore.py` to rebuild the offline chart and open explore.html in a browser.
