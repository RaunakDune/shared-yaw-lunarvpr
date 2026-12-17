# Evaluation plan

Fixed after development on 901 and 2101–2104, before reading scores on 3101–3108. This is a local record, not an independent preregistration.

- Primary method is `shared` in match.py, using the frozen v2 softmax-run patch backbone, with no aggregation head. No global descriptor fusion or new training. Primary comparator is `v2nv`, v2 fine-tuned NetVLAD seed 0. Use the whole 150-reference gallery per terrain, the top-ranked image and an unweighted mean over terrains 3101–3108. Success requires position error strictly below 10 m and absolute wrapped yaw error strictly below 60 degrees. Use a paired Student interval and an exact two-sided sign-flip test over the eight terrain differences. Seven illuminations at the same pose are repeated observations.
- Key mechanism comparison is `shared` versus `indep`, in which the skyline and visual bands can rotate separately. Also report band-only and contour-only scores. Repeat using identical NetVLAD patch weights (`nshared` vs `v2nv` and `nindep`). All other comparisons are secondary or exploratory.
- Include original 1001–1003 as a separate historical benchmark. Include v2 softmax and zero-shot SALAD. Report R@1 by light and 3/5/10/20 m, R@5 at 10 m, and a map-vote and shortlist control. No query position, heading, light, order or condition enters a retrieval score. Use position only in the separately marked gallery map control.
- No best-of-test selection. Sensitivity controls include reversing terrain shifts, a 4-pixel contour bias, zero relative yaw, profiling instead of marginalizing, independent band motions and a five-displacement flat-ground approximation. None supersede the primary result.

