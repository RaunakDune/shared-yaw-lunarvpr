# Perspective experiment

The primary endpoint is single-frame station Recall@1. Count ties, confidence below 0.1 and missing horizon decisions as failures. No neighboring frames or known query orientation. Use all 261, 348 and 575 eligible frames from Apollo 15, 16 and 17 respectively. Use merged profiles for 15 and regional profiles for 16 and 17. Use the archived processed contours and 49° field of view, substituting archived film contours and 512 × 60/54 pixel focal length wherever calibration passed on 16 or 17. Compare against the prior joint solver with this same input policy. Report film subsets separately. Test paired changes by exhaustive station sign flips within mission. No selection by score or by site.

Fit model settings before running on the Apollo contours. No learned weights. This is a local code and input freeze. These missions and baseline scores were studied previously. No prospective real-world holdout or external preregistration is claimed.
