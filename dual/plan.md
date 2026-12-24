# Dual representation protocol

Fit separate far and near heads and a pooled control. Use the earlier regional simulation training blocks for score calibration and weight regional and local simulation equally for normalized translation error. The two local calibration regions are excluded from training. Freeze the minimum-error gate (reject all) and the lowest log-loss positive weight (0.5).

Primary comparison is gated dual versus sky on masked Apollo station hits and mean log loss. Compare forced fusion with pooled weights, distant only, hard pose, shifted landmark indices and a zero-threshold agreement gate. Apply the gate at the distant winner to the whole panorama for recognition. Score conditional translation at the true station in simulation. Report masked missions separately and together. Assess uncertainty by resampling stations within missions. No further selection on held-out results.
