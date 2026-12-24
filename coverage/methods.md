# Acquisition and scoring

We rendered 24 headings at 15 degree intervals, two illumination directions and five observer positions per station. The extra observers lie 20 m east, west, north and south of the center, each 1.6 m above local terrain. The [first-return renderer](../range_learning/surface.py) samples the terrain independently at each position. The center depths are checked against the previous experiment. Apollo reference maps use NAC stereo terrain at 2, 2 and 5 m spacing respectively, with 50 m regional infill and distant terrain. Minimum native coverage over the input windows was 61.1% for Apollo 15 and 100% for 16 and 17.

## Learning

Regions 0, 1, 3 and 5 provide 384 simulated query frames. Queries use separate perturbed surfaces, displaced cameras and varied sunlight. Each training pair uses a heading nearest the known yaw. A projected reference point must lie in front of the query camera, inside its cropped image, and agree with query first-hit range r to within 1 m plus 12% of projected horizontal distance. We count 14,034 visible pairs above 4 m, including 7,047 below 100 m. These are correlated observations.

A shared 384/192/96/48 network transforms frozen DINOv2 patch features. Maximize similarity over the two illumination references and use cross-entropy over 256 query cells at temperature 0.065. For reference points between 4 and 100 m a second network predicts whether a point is visible and the true cell is among the top eight. Inputs include the average reference embedding, strongest query embedding, range, maximum logit and negative log probability of that match. Train with binary cross-entropy and stop gradients through these inputs. The target changes as the descriptor learns. The output estimates match usability, which combines visibility and recognition. It is not a pure occlusion probability.

## Station and offset inference

Use the three archived masked skyline hypotheses on Apollo and one noisy attitude in the simulation diagnostic. Keep angles fixed. Each reference position is a possible camera location shared by the panorama. From its nearest heading, project each first-hit point into that attitude at the reference position. Keep 4 to 100 m points inside the crop. Sum top-eight probabilities times a Gaussian with 32 pixel standard deviation about the projection in 512 pixel image coordinates to get mass m. Define weight a as predicted usability divided by 0.05, clipped to [0.05,5]. The score is

    L = sum(a log(1 + m / 0.025)) / (2 + sum(a)).

For each frame and offset integrate over attitudes by log-sum-exp of twice skyline evidence plus w L. Frames with no valid skyline contribute zero. Sum over frames divided by the square root of panorama size. Marginalize over the uniform discrete offset prior and normalize over candidate stations. These are empirical scores. For simulated translation, take the probability-weighted mean offset conditional on the known site. The convex hull of the five offsets excludes every true 30 m displacement.

The center64 and multi64 controls keep one quarter of each 16 by 16 grid. The equal control divides 256 ray indices among the five offsets by remainder modulo five before visibility filtering. This matches the sampled ray count only. Rendering and feature extraction still use all five viewpoints. Plain assigns unit weights. Shift moves the eight candidate matches and their masses by 73 reference indices while retaining point weights. All controls use the same calibrated coefficients. Counts of visibility and shortlist success use the true heading and known projected cell in a separate diagnostic.

## Replay

Run `python study.py` then `python audit.py` from coverage/ with NumPy and Python 3.11+. Replay uses the released score archives. To regenerate on the original Joshi data, run `python ../coverage/bank.py 0 1 3 5 7 9` from dense/, then `python learn.py`, `python score.py fit` and `python study.py fit` from coverage/. Freeze the outputs. Run bank.py from dense/ with 2 4 6 8 10 11 15 16 17 and then `python score.py test` from coverage/. Generation uses one CUDA GPU. The manifests record this run and hashes may differ after retraining.
