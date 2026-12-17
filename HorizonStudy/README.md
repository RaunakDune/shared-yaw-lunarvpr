# Galatea experiment · Matching lunar skylines and visual features under one camera rotation

**The primary method beat fine-tuned NetVLAD on all eight fresh LunarSim v2 terrains.** Mean Recall@1 rose from 78.92% to 86.58%. Replacing only the matching stage while reusing NetVLAD's own backbone reached 88.99%. The strongest evidence concerns synthetic, level-camera retrieval within one known terrain. This study does not establish performance on lunar photographs.

## What changed

For each candidate, ask which relative camera rotation explains the skyline, then whether the visual features in four horizontal bands support that rotation. Rather than selecting a rotation first, sum the combined evidence over plausible rotations. This lets a sharp cue resolve a broad or ambiguous one. It also penalizes candidates whose best skyline and visual matches require incompatible rotations.

The matcher consumes one query image, a gallery and nominal camera intrinsics. No query pose, illumination label, sequence context, digital elevation model or externally estimated attitude enters the main method. The shortlist variant additionally uses NetVLAD scores. Only the map-voting control uses gallery positions and headings. The gallery mean used for feature centering is computed separately for each terrain.

[Mathematical derivation and related work](Method.md) · [Evaluation plan](Protocol.md) · [Reproduction and metric keys](Reproduce.md) · [All scores](results/summary.csv) · [Terrain results](results/terrain.csv) · [Paired statistics](results/paired.csv)

## Evidence

The primary method uses the frozen DINOv2 backbone from Galatea's v2 softmax run, discards its aggregation head and never calls NetVLAD for ranking. The same-backbone variant uses the NetVLAD-trained patch tokens before its head. All trained models use archived seed-0 weights. No new neural weights were fitted.

| Method | Fresh R@1 | Fresh R@5 | Hard-light R@1 | Correct under all 7 lights | Original R@1 |
|---|---:|---:|---:|---:|---:|
| Zero-shot SALAD | 39.02 | 67.44 | 25.92 | 1.92 | 39.78 |
| Fine-tuned Galatea softmax endpoint | 75.74 | 93.83 | 63.25 | 29.67 | 74.10 |
| Fine-tuned NetVLAD | 78.92 | 95.15 | 67.53 | 36.25 | 78.16 |
| NetVLAD and gallery map vote | 80.17 | 94.82 | 69.39 | 38.83 | 79.30 |
| Visual bands alone, softmax backbone | 81.30 | 96.02 | 71.97 | 44.25 | 78.44 |
| Independent rotations, softmax backbone | 85.58 | 97.81 | 79.69 | 59.83 | 84.10 |
| **Shared yaw, primary** | **86.58** | **98.06** | **80.64** | **60.58** | **85.11** |
| Visual bands alone, NetVLAD backbone | 85.36 | 97.30 | 77.00 | 52.42 | 83.59 |
| Independent rotations, NetVLAD backbone | 88.27 | 97.90 | 83.19 | 66.33 | 87.59 |
| **Shared yaw, NetVLAD backbone** | **88.99** | **98.43** | **83.86** | **66.08** | **88.48** |
| Same method restricted to NetVLAD top 10 | 88.62 | 97.38 | 82.97 | 63.25 | 87.65 |

All cells are percentages. Success requires a reference within 10 m and a wrapped heading error below 60°, with strict inequalities. Hard lights are C2 (6° elevation), C5 (opposite azimuth) and C6 (opposite azimuth, 8° elevation). The all-seven metric counts poses that succeed under every light. The independent NetVLAD-backbone variant narrowly wins that metric over shared yaw.

**Primary comparison.** The protocol was fixed after inspecting t901 and four new development terrains (2101–2104). The fresh evaluation used eight disjoint terrain seeds 3101–3108, 150 gallery images per terrain and 1,200 jittered poses each rendered under seven lights. There were 7,273 successes in 8,400 queries, versus 6,629 for NetVLAD. The method rescued 1,102 NetVLAD misses and lost 458 successes. The paired gain was **7.67 percentage points**, approximate 95% paired t interval **5.91 to 9.42**. All eight terrain gains were positive, with a two-sided exact sign-flip p of 0.0078. The original three v2 terrains (1001–1003, 3,150 queries) were analyzed separately because they had been inspected in earlier work.

**Secondary comparison.** Holding the NetVLAD-trained backbone fixed, shared yaw recovered 1,125 misses and lost 279 successes. It gained **10.07 points** with an approximate interval of **8.09 to 12.05** across terrains. With the tighter 3 m radius it scored 67.26%, versus NetVLAD's 58.31%. Under the hardest opposite, low Sun condition C6 it scored 80.42%, versus 62.92%. In matched light C0 the difference was smaller, 95.58% versus 93.50%.

Uncertainty uses eight paired terrain differences, not 8,400 independent trials. The t interval relies on an approximate model for those differences. The sign-flip test assumes sign symmetry under the null. Secondary comparisons are descriptive and unadjusted. These are new draws from a single simulator, with one training seed per model. They cannot measure training variability or a change of imaging domain.

## Which idea earned the improvement?

On the NetVLAD backbone the progression was 78.92% with the global descriptor, 85.36% with angular band matching, 88.27% after adding the skyline with independent rotation and 88.99% after requiring a shared yaw. The first change also adds gallery centering and considerably more pairwise work. It does not isolate the effect of angular alignment alone.

- **Shared rotation adds a smaller, measurable gain.** On the primary backbone it added 1.00 point over independent rotations (95% interval 0.71 to 1.29, eight wins). On the NetVLAD backbone it added 0.71 points (0.07 to 1.36, six wins). Most of the gain over NetVLAD precedes this step.
- **A contour alone is insufficient.** Robust contour matching scored 56.11%, below the simpler best-shift height RMS control at 60.40%. The joint result does not prove the robust kernel is optimal. Reversing the sign of the visual shifts lowered 88.99% to 77.10%. A four-pixel query contour offset reduced it to 80.58%.
- **More complicated models did not reliably help.** The flat-ground translation extension gained just two additional successes overall, +0.024 points (interval −0.24 to +0.29). Maximizing the joint score plus prior reached 89.18% in an exploratory control. The evidence does not support a claim that marginalizing rotation beats maximizing it.
- **Cost matters.** The full matcher evaluates 113 yaw hypotheses for each image pair and stores four bands of 20 vectors of width 768, about 120 KiB per reference in half precision plus the contour. This is a different cost regime from one global dot product. The ten-candidate control masks precomputed pair scores and establishes shortlist accuracy only. No deployed speedup or power efficiency was measured.

## When the camera tilts

The historical benchmark was perturbed by projecting query images through a calibrated rotation with independently signed 2.5° pitch and 1.5° roll for each pose. Signs repeat across lights. Border replication and bilinear interpolation make this an image-warp stress test, not a new physical render. References were unchanged.

After observing the failure, I tested a correction that fits each trial skyline difference to two functions of query bearing, $A\cos\alpha+B\sin\alpha$. These approximate the vertical displacement from small camera rotations. Least squares estimates both coefficients on the overlap. Subtract the fitted curve and its finite difference before computing the height and slope scores, then penalize $(A^2+B^2)/(2\cdot12^2)$ in log-score units. No injected tilt information enters the fit. The patch bands remain uncorrected.

| Historical R@1 | Level | Tilted |
|---|---:|---:|
| NetVLAD | 78.16 | 69.62 |
| Primary shared yaw | 85.11 | 63.78 |
| Primary with tilt fit | 83.21 | 73.84 |
| NetVLAD backbone with shared yaw | 88.48 | 64.10 |
| NetVLAD backbone with tilt fit | 86.89 | 79.81 |

The correction sacrifices some level-camera accuracy because a wrong candidate can also fit away part of the contour. Its benefit under tilt is exploratory. Validate it on new physical camera renders with continuous pitch and roll, missing horizons and uncertain intrinsics before treating it as a general solution.

## Publication boundary

The defensible contribution is the measured effect of matching angular features and the skyline under a common latent camera rotation, with the independent-rotation counterfactual. Prior work already covers lunar skylines and visual column alignment. A targeted search cannot establish complete originality. The current comparison includes Galatea's NetVLAD implementation, its trained softmax alternative and zero-shot SALAD. It does not establish a win over all VPR systems.

The next decisive experiment should hold out the terrain generator as well as seeds. Use independent measured topography and a separate rendering pipeline, then rover or Apollo photographs with strict separation of reference-generation training data. Vary yaw beyond the present prior and include partial sky obstruction, changed cameras and multiple galleries. Compare against stronger local matching methods at matched candidate count, compute and memory.

