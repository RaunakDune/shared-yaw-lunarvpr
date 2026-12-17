# Pre-Apollo evaluation

Use the joint model as primary. Compare with the independent Student-t baseline under identical pose proposals and integration grids. Include AR-only and visibility-only ablations. Compare each model after fitting one temperature to the same simulated calibration blocks. No Apollo label, score, image or summary enters temperature estimation. The pose prior, contour extractor, candidate maps and scale grid are inherited from earlier studies which examined these missions. This is a new model freeze on familiar photographs.

Calibration uses Imbrium, northern farside and north polar simulations. Reserve Tranquillitatis, southern farside and south polar blocks for synthetic testing. Test all four paired conditions per camera. The held-out results were inspected before the photo run. No hyperparameters were changed after these results.

Primary endpoints are pooled strict station Recall@1 and mean negative log probability of the true station over 1,184 photos. Also report Brier score, ten-bin ECE, accuracy above 0.90 confidence and per-mission results. Use the previous simulation temperature only as a historical comparator. Count ties and rejected views as failures for retrieval, and assign uniform probabilities on abstention. The station sign test is descriptive. Compare a coarser quadrature rule for numerical sensitivity.
