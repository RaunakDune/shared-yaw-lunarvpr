# Can soft landmark assignments improve lunar localization?

Unbalanced optimal transport (UOT) chose the same stations as the pose graph for all 52 Apollo panoramas. The earlier robust bundle corrected one additional panorama, Apollo 15 group 9. Allowing landmarks to compete also failed to improve the recovery of known correspondences in simulation.

[Pre-evaluation freeze](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/105fe23) · [Plan](plan.md) · [Calibration grid](config.json) · [Apollo predictions](apollo.csv) · [Geometry](apollo.json) · [Replay](replay.txt) · [Pair counts](recovery.txt)

## Frozen results

The [continuous study](../continuous/README.md) supplies 1,184 photographs grouped into 52 panoramas at 31 stations. Mission and panorama membership are known. A fifth of cross-panorama tracks were withheld by connected component before graph construction and fitting. These missions have been used in earlier experiments. The freeze applies to this comparison.

| Method | Sim /48 | Split /96 | A15 /14 | A16 /16 | A17 /22 | Apollo /52 | Log loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pose graph |46|85|12|15|21|48|.50502|.11051|.07249|
| Earlier robust bundle |46|85|13|15|21|49|.49199|.09858|.04790|
| Fixed matches |46|85|12|15|21|48|.49569|.10264|.04463|
| Downweight only |46|85|12|15|21|48|.49602|.10250|.04563|
| Row normalization |46|85|12|15|21|48|.49622|.10307|.04442|
| Balanced transport |46|85|12|15|21|48|.49586|.10278|.04466|
| UOT |46|85|12|15|21|48|.49628|.10279|.04533|

The last three columns cover Apollo. Lower is better. All five new scoring variants improved log loss over the graph. Fixed matches did slightly better than UOT. The UOT minus fixed log loss difference was +.00059, with a descriptive 95% interval of [−.00122, +.00273] from 20,000 paired station resamples within missions. Graph connections make stations dependent. The small improvement in calibration error over the earlier robust bundle came with worse log loss and Brier score. All 36 UOT predictions above 90% confidence were correct, compared with 37/37 for the graph.

## What moved?

At the graph station choices, 3.38% of transported mass went to alternative slots. Just 11 of 11,342 rays preferred a different landmark, and 2,243 had total outgoing mass below 0.5. Mass is a soft weight, with no probability calibration. Apollo has no verified point identities or surveyed camera centers in this test.

We predict the last ray of each withheld track using the earlier rays and the fitted cameras. Median errors in degrees at identical graph station choices follow.

| Tracks | Earlier robust | Fixed | Balanced | UOT |
|---|---:|---:|---:|---:|
| All 907 |3.194|3.177|3.175|3.168|
| At least three views, 278 |.223|.222|.215|.238|
| Apollo 15, 34 with ≥3 |9.388|9.402|9.451|14.923|
| Apollo 16, 10 with ≥3 |25.049|25.046|25.054|25.069|
| Apollo 17, 234 with ≥3 |.187|.183|.183|.194|

Two-view tracks rely on the DEM range of one ray. Longer tracks permit triangulation, but Apollo 17 dominates this subset. False matches can inflate both errors. The small pooled improvement across all tracks did not carry over to longer tracks. UOT kept the graph stations, so its final fit gave the same errors.

## Where correspondence fails

We reconstructed simulated point identities after evaluation. Each observation votes for the track of its highest-mass slot. Precision counts pairs with the same physical identity among pairs linked by those votes. Recall uses all true pairs among available fitting observations, including pairs split across provisional tracks. Artificial false observations never count as true links.

| Method | Complete precision / recall | Split precision / recall |
|---|---:|---:|
| Original tracks |68.5% / 72.1%|68.4% / 37.9%|
| Balanced |67.9% / 71.5%|68.5% / 37.9%|
| UOT |67.3% / 70.6%|68.3% / 37.8%|
| UOT, retaining rows with mass ≥0.5 |86.8% / 22.6%|85.3% / 18.1%|

The threshold is a diagnostic only. The solver uses soft weights. Of 1,018 true pairs missed by the original complete tracks, only 408 had any common candidate track. On split sweeps this fell to 965 of 10,932. These are optimistic upper bounds on recoverable missing pairs, since individual choices can conflict. Even on complete sweeps, UOT lost 55 true pairs on balance. A useful next test would propose candidates across photographs before forming tracks, then measure candidate recall before fitting poses.

## Model and calibration

Each photograph supplies one destination slot per original feature, pointing to a shared 3D landmark. A ray can choose its original slot or a neighbor in the symmetric six-nearest bearing graph of that photograph. The solver cannot introduce missing features or revive previously discarded components.

For transport weights A and reference R, minimize

    sum(A * C) + ε KL(A || R) + ρ KL(A 1 || 1) + ρ KL(Aᵀ 1 || 1)
    + sum(||translation||² / 20²) + sum(||rotation||² / 0.035²).

KL uses the generalized form x log(x/y) − x + y summed over entries. R gives the original slot 0.8 and divides the rest equally, or assigns 1 to a singleton. C is one minus DEM reliability times 1/(1 + squared residual / 0.018²). The residual combines unit-ray chord error with a weak log-range constraint scaled by the DEM range spread. See [implementation](transport.py).

Alternate 60 Sinkhorn updates with damped block Gauss–Newton steps for landmarks, panorama translations and per-photo rotations. Use up to 14 outer steps globally and six per local candidate. Final plans use 100 updates for UOT and 500 for approximate balanced transport (maximum saved Apollo row error .00328). Local fits hold neighboring cameras fixed. Mean mass-weighted compatibility per original track adjusts the log odds of the top two stations while preserving their combined probability. This is conditional re-ranking with point estimates of pose.

Even simulation regions 0, 2, 4 and 6 selected ε=.15, ρ=.55, original weight .8 and log-odds multiplier 3. Mean calibration loss fell from .42775 to .42724. All five new controls share that setting where applicable. The previous robust solver retains its original multiplier 8 and rejection rule. Its comparison includes scoring and calibration differences. On odd regions, UOT log loss was .08706 for complete sweeps and .40733 for split sweeps, versus .08744 and .40724 for the graph. Median regional position errors were 35.96 and 34.99 m for UOT versus 35.97 and 34.99 m for the previous bundle. Both protocols use the same terrain.

## Replay

Use Python 3.11+, NumPy and one BLAS thread. Run study_fit.py in ../continuous first to rebuild the evaluation caches. Then run these commands here.

    python checks.py
    python experiment.py
    python audit.py
    python synthetic_audit.py

The console labels the graph sky and UOT full in paired comparisons. The NPZ files contain station logits, track tables, transport weights, withheld errors and UOT geometry. The audits verify earlier station decisions, replay final bearings and check transport convergence. To reproduce calibration, run prepare.py in ../continuous and then experiment.py fit in a separate copy of this folder without freeze.sha256.
