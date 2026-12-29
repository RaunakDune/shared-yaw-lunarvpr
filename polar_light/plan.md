# Plan: image networks for ground under a moving polar Sun

Written before any network was run on the two new sets of real photographs and before the new simulated test ground was made. This file, the programs and the pictures are frozen in a first commit (`freeze.sha256`, `inputs.sha256`, `networks.sha256`). A second commit adds the networks of round 2 and the choice, still before any test. The programs were tried once on random numbers in place of descriptors.

## Question

Training on simulated Moon photographs improved the image networks of Galatea2 on simulation, on Apollo film and on Curiosity photographs. On laboratory photographs of polar light it made them worse than SALAD as published. Why, and can training on simulation repair it?

## What is known before the freeze

The laboratory pictures (POLAR stereo dataset) were scored in the last study and served the diagnosis here. They are no longer a test. The results of `e1.py` to `e5.py` and `simlab.py` were seen, among them the effect of mixing published and tuned weights on the laboratory pictures. The mixtures are therefore reported but cannot count as confirmed there.

- The loss is as large on simulated sandboxes, with and without rocks, and disappears when the lamp does not move.
- In 80% of the earlier training pairs the direction of the Sun changed by less than 30 degrees, and in 85% the cameras stood more than 3 m apart.

**Hypothesis.** The networks learned that shadows are a reliable mark of a place, because close ground under a very different Sun was almost absent from training.

## Networks

All are SALAD with the last four blocks of DINOv2 and the aggregation tuned, one network at 224 and one at 322 pixels, as in Galatea2. The new training pictures show close ground (`box_train.py`): 84 groups of up to fourteen places, 1.2 to 5 m away, three visits each under Suns of any direction, 70% of them below 12 degrees.

- **Round 1**, `n2.pt` (224) and `n1.pt` (322): start halfway between the published weights and those of Galatea2, 2,000 steps, 35% film-like pairs, 20% clean pairs, 45% close ground.
- **Control**, `n3.pt` (224): as `n2.pt`, but the old and new pictures of close ground come from one visit, so the light never changes.
- **Mean**, `s224.pt` and `s322.pt`: the mean of the weights of round 1 and of Galatea2.
- **Round 2**, `n5.pt` (224, 2,000 steps) and `n4.pt` (322, 1,000 steps): start from the mean, 40% film-like, 25% clean, 35% close ground. Added when round 1 had lost 6.5 points on the ground of Galatea2.

## Choice

On simulation only: near ground of `ground_pl.py` with seed 21 (lamp moved, camera moved) and the calibration ground of Galatea2 (documentation photographs, panoramas). Candidates are the pairs of round 1, the mean and round 2, all four networks of Galatea2 and round 1 together, and the Galatea2 networks mixed half and half with the published weights. The candidate with the largest mean of the four shares is chosen among those that lose at most 5 points against Galatea2 on documentation photographs and on panoramas. The choice is written into `chosen.json`, all shares into `data/judge.json`.

## Tests after the freeze

1. **POLAR Traverse** (Hansen, Wong and Fong 2024). Eleven places 1 m apart, six camera settings, two viewing directions. The new visit has the lamp on another side. Right: the same place among eleven.
2. **LunaPolaris** (van der Meer and others 2025). Nine drives along one route of about 30 m: three layouts, each under ceiling lights, a high and a low spotlight. The new drive has another light on the same ground. Right: a camera within 0.5 m and 30 degrees. The primary test sees only ground, a second one the whole picture with the walls of the arena.
3. **New simulated near ground** (`ground_pl.py`, seed 31, 16 groups of twelve places).
4. **Ground of Galatea2.** The 66 stations in the Artemis candidate regions of the last study and the known Apollo film, images alone. These were scored before by the old networks.
5. **A second look** at the laboratory pictures and the Curiosity returns.

The squares cut from the pictures of 1 and 2 follow from camera height, tilt and focal length. Pictures of one drive and one view were looked at to check that they show the ground. Nothing was scored.

## Primary outcomes

| | Comparison | Supported if |
|---|---|---|
| A | POLAR Traverse: chosen networks less Galatea2 networks, share of right places | the 95% interval lies above 0 |
| B | LunaPolaris: the same, mean over the 18 pairs of drives | the 95% interval lies above 0 |
| C | New near ground, moved lamp, same camera place: chosen less Galatea2 networks | the 95% interval lies above 0 |
| D | 66 Artemis stations, six documentation photographs, images alone: chosen less Galatea2 networks | the 95% interval lies above -5 points |

Secondary: the same comparisons with SALAD as published, the control network against its twin `n2.pt`, and mixtures.

Intervals are percentiles of 10,000 bootstrap samples of places: the eleven positions (A), pieces of the route of four pictures each (B), groups of twelve places (C), stations (D). A place counts with all its lights and settings. Ties count as wrong. Visits without a right old picture are left out for all networks and counted.

All results are reported, supported or not.
