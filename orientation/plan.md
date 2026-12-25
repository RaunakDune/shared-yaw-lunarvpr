# Surface orientation protocol

Train nonnegative multiscale weights on simulation blocks 0 and 2. Calibrate gains by station log loss on block 4. Each block has 12 sites under four illuminations. Exclude both legacy polar blocks with implausibly high solar elevations. Lock before rendering or scoring any test query in this study.

Primary method is joint normal-axis and solar-projected derivative evidence added to the calibrated skyline. Compare skyline, each term separately, wrong Sun (+90 and +180 degrees), displaced templates and solar perturbations of plus or minus one degree in both coordinates at the same joint weights. Secondary tests omit the skyline score or add the learned increment to the existing masked bundle. Never tune on Apollo or polar data.

Test the standard nonpolar simulated blocks 1, 3, 5. Generate four independent polar candidate sets of 12 stations each near 86 N and 86 S with paired 1, 3 and 5 degree illumination. Report all sweeps, including zero-support ties as failures. Test all 52 masked real panoramas with common mission-site ephemerides evaluated at their catalog or journal times. The previous Apollo and nonpolar benchmarks have been studied repeatedly.

Report top-1, log loss in bits and multiclass Brier. Bootstrap station clusters within each mission or block 20,000 times, keeping repeat observations together. Compare accuracy and probability scores with the controls before attributing a change to solar information. No claim of independent real polar validation.
