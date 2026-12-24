# Terrain relief from independent feature tracks

Use the previous masked panorama observations. Reserve every fifth track by seeded permutation before camera fitting. Train a logistic depth reliability model on simulated blocks 0 and 2. Blocks 4 and 6 calibrate relief strength by station log loss. Retain the existing simulation-calibrated pivot scale. Freeze before scoring blocks 1,3,5,7 and masked Apollo 15,16,17.

The primary comparison is persistent relief versus pivot, using panorama accuracy and bits. Count tracks observable at three or more frames, last-view predictability, effective support and active panoramas. Test reversed and flat terrain, two-view tracks, uniform weighting and absolute elevation. Secondary test adds the same local likelihood difference to the archived robust bundle. No further fitting. Bootstrap stations within missions. Use one known panorama per query for the primary test. The archived bundle also uses other panoramas.
