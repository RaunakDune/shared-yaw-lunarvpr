# Dense terrain experiment

Frozen after simulation, before extracting dense Apollo scores. The missions have been studied in earlier experiments. This is a new frozen comparison on reused benchmarks.

Fit on regions 0, 2, 4 and 6. Report 1, 3, 5 and 7 separately from the fit set. Each has 12 candidate sites with three paired clear and occluded images per site. For each station use the highest skyline score over 720 yaw hypotheses with fitted pitch and roll. Use this single pose for depth discontinuities, annular depression edges and local shading under 16 lights. Control by adding 90 degrees to ground yaw only. Do not tune on photographs.

Subtract the within-query station mean from each channel. Set all evidence to zero below 0.1 mean skyline confidence. Divide by training RMS with floor 0.01 and clip to ±5. Fit station softmax by minimizing mean log loss plus 0.005 times squared coefficient norm over [0,8] per active channel. The primary comparison is full versus sky. Report single additions and the rotated control with full weights.

Score all archived Apollo 15, 16 and 17 queries within mission. Use nominal 15 and available film corrections on 16 and 17. Count tied first places as misses, retain uniform probabilities for abstentions and assign fractional credit among tied classes for ten-bin calibration error. Report strict hits, natural log loss, multiclass Brier sum, calibration error, average confidence and performance above 90% confidence. Compare paired changes with 20,000 station resamples within each mission or simulated region. Intervals condition on these regions and candidate lists. Count projected support at the true station with at least ten pixels per cue. No pose or lighting labels enter the matcher.
