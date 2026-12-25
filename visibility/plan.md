# Frozen plan

Train on simulation 0, 2 and the previous 1 to 5 degree blocks 8 and 10. Calibrate on 4, 9 and 11. Validate on 1, 3 and 5, four new south polar blocks at 86 S with Sun center elevations 0.15, 0.45 and 0.85 degrees and the 52 previously studied fiducial-masked Apollo panoramas. Candidate sets stay within each block or mission. Each simulated station is observed on one trajectory repeated under the assigned lighting.

Select frames 0 and 1 then adaptively choose up to four more. Only chosen frames supply evidence or quality. Use a predicted erasure and symmetric station vote with a spacing discount. Compare farthest spacing with the same decoder, ungated fusion and skyline alone. Compare first crossing after at least two valid views and compulsory decisions after six. Ties count as failures on compulsory decisions. Calibrate the mixture threshold to maximize coverage in the ordered grid under 10% empirical selective error. Use the same threshold for controls. Report 0.90 and 0.99 sensitivity. These are empirical operating points without safety guarantees.

Primary endpoints are fraction receiving a fix, error among issued fixes, mean frames and correct fixes per attempted panorama. Also compare forced top-1, log loss and Brier score. Resample stations within each block or mission for paired uncertainty. No tuning on these test sets.
