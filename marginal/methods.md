# Attitude marginalization and the masked bundle comparison

## Image inputs

All methods use the [same fiducial masks](../semantic/methods.md), frame calibration, mission candidate list and known panorama membership. We rebuild the sky contours, image features, relative rotations and cross-panorama correspondences from masked photographs. We inpaint 15-pixel disks before feature detection and exclude nearby sky samples and keypoint centers. Feature descriptors may still span the inpainted area. Estimated cross positions are approximate on unrectified film. The test controls the visible marks while retaining the previous film calibration.

## Discrete attitude model

For frame i at station s, we retain the strongest skyline heading and two alternative peaks. The 0.5-degree search excludes the previous peak and 14 bins on either side. Every retained heading includes its own fitted pitch and roll. We render the terrain at each pose and compare projected log-depth jumps to local image gradient axes. Contrast reversal leaves the orientation term unchanged. An image with mean sky confidence below 0.1 supplies zero evidence.

Write S for the skyline score, B for boundary alignment and R for a camera rotation. Adjacent masked frames with a verified relative rotation L have a bounded mismatch

    d(a,b) = max(0, 3 − tr(R_i(a)ᵀ L R_{i+1}(b)))
    C(a,b) = d(a,b) / (d(a,b) + 2 − 2 cos(10°)).

Missing links contribute zero. For n views, station evidence is

    Z(s) = log Σ_{a₁,…,aₙ} exp[β (Σᵢ (Sᵢ(aᵢ) + w Bᵢ(aᵢ)) − λ Σᵢ Cᵢ(aᵢ,aᵢ₊₁))] / √n.

The division is applied to the log sum. We subtract the station mean and normalize with softmax. A uniform prior over the three states contributes a constant which cancels. Forward recursion computes this sum exactly on the retained states. The distribution is conditional on three proposals per frame, without integration over the rest of continuous attitude space. The MAP control replaces log-sum-exp by max with all weights unchanged. The mirror control reflects boundary templates. Separate sky-only and independent-frame models use their own constrained simulation optima.

## Fitting and testing

One lighting condition per block was selected by integer division of the block index by two. In order, the settings are original and opposite solar azimuth at 8°, then original and opposite at 28°. Even blocks are used for fitting, odd blocks for evaluation. Each split contains 48 panoramas of 12 views. Solar condition and geography vary together across blocks. This is not a paired estimate of a solar effect. The [prior solar experiment](../semantic/README.md) tested repeated lighting changes.

[The search](config.json) minimized station log loss on 48 parameter combinations. The unrestricted and positive-weight optima agreed at β = 2, λ = 2 and w = 4. The inverse temperature is at the upper end of the search. Calibration losses were 0.384 for the full model, 0.415 for sky-only and 0.386 for independent frames. The [freeze](freeze.sha256) covers the calibration data, scoring programs and previous method manifests. The linked terrain banks and raw photographs remain external.

The masked robust bundle reuses the simulated calibration from [geograph](../geograph/config.json) and [continuous](../continuous/config.json). It considers five position hypotheses, fits the pivot model and builds a mission-wide graph, withholding every fifth shuffled component of cross-panorama matches before graph fitting. The robust bundle fits shared landmarks and camera corrections, then adjusts the log odds of the top two stations. The attitude chain sees one panorama at a time at the station center. The comparison tests two complete pipelines. Within-chain controls are needed to isolate the contribution of marginalization.

## Numerical checks and replay

The first Apollo run stopped before station scoring because a small number of regenerated boundary scores differed by more than 0.00001 from the earlier semantic cache. Center horizons in the multioffset bank use float32 while the earlier maps use float64. Their maximum elevation difference is below 0.000001 degrees. The [validation wrapper](recheck.py) changes the tolerance on this single comparison to 0.001. It leaves pose generation, scores, model weights and station inference untouched. The masks and visibility checks are unchanged. The numerical audit substitutes the earlier pose and boundary values for the first mode and checks whether any station changes.

For local reproduction use Python 3.11+, NumPy and one BLAS thread from this directory.

    python checks.py
    python chain.py simulation
    python recheck.py apollo
    python audit_chain.py
    python support.py
    python replay_bundle.py

The last command cross-checks the masked bundle implementation on archived unmasked inputs. To refit in a separate copy without freeze.sha256, run chain.py fit. For image-level reproduction run measure_pose.py for simulation and recheck.py for Apollo with mission numbers as arguments from the original Linux dense directory. Use the [semantic setup](../semantic/methods.md) with the semantic scene and relighting arrays, sweep_links.py, extract_tracks.py and overlap.py available. The measurements used CPUs on the original server. The NPZ inputs contain pose candidates, boundary arrays, masked links and, for Apollo, track and five-position proposal archives. The output archives include station logits and bundle diagnostics.
