# Joint camera and terrain refinement

Use the same masked observations and camera split as ground_gp. Train motion scales and terrain covariance on simulated blocks 0 and 2. Calibrate noise and terrain scale for last-view prediction on 4 and 6, then select a terrain score weight by station log loss there. Freeze before odd blocks and Apollo 15, 16 and 17.

Primary geographic comparison is the calibrated model against pivot, and as an increment to the earlier robust bundle. The selected weight is zero, so both comparisons are exact fallbacks. To test the fitted geometry directly, also re-run the original skyline search with the updated relative rotations. Test unit-weight terrain evidence and reversed relief, fixed pose, rotation corrections only, translation corrections only, independent terrain, and conditioning on the fitted pose instead of marginalizing it. These diagnostic choices were made after simulation calibration and before test scoring. No further selection.

Withhold the final observation of each reserved track simultaneously for predictive testing. Report hits at 0.015 ray chord error on connected tracks spanning at least three photographs. Use all observations for geographic scoring and synthetic inverse-depth error. Compare nominal and simulation-calibrated intervals. Resample stations within missions.
