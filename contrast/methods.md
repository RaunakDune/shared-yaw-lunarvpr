# Terrain-conditioned contrastive retrieval and Shared-Yaw

## Data and splits

Each known mission or simulation region supplies a candidate list. Gallery construction assumes access to station coordinates and maps. Training uses 48 sites from simulation blocks 0, 2, 4 and 6. Blocks 1, 3, 5 and 7 have 48 other sites for evaluation. No training or calibration uses Apollo images or labels. These Apollo missions have appeared in previous studies, so the freeze protects the current comparison only.

For each station render a perspective camera over the terrain in [dense/terrain.py](../dense/terrain.py), with curvature, visibility, surface normals, a nominal 49 degree field of view and an eye height of 1.6 m. Use 24 headings spaced 15 degrees apart, pitch -10 degrees and zero roll. Two opposing solar azimuths at 17 degrees elevation give 48 gallery images per site. Intensity uses a clipped normal-light dot product, ambient floor and black sky. No cast shadow or detailed reflectance model is used in the gallery. The Apollo 15 gallery includes local NAC elevations. The Apollo 16 and 17 galleries here use the regional terrain archive. This choice limits fine-scale comparisons.

Training adds two perturbed views per station-heading cell, with random illumination, heading jitter up to 5 degrees, pitch from -18 to 0 degrees, roll within 12 degrees, noise and photometric changes. This yields 4,608 training images. Only the two standard views enter any retrieval gallery. For calibration use 576 separately rendered query frames in 48 sweeps at the training sites, with one archived illumination per block. They share station geography with training. They provide no independent performance estimate.

Queries follow the [masked study](../marginal/methods.md). Reconstruct the original film inputs and check their pixel hashes, inpaint radius-15 disks at the 25 estimated grid points on each 512 pixel image, then resize to 224. Archived skyline poses also use the masks and exclude nearby skyline support. Earlier film calibration remains in place. Masking controls visible marks while retaining that calibration. The same simulator mask convention applies to synthetic queries.

## Representation and training

Use the [DINOv2 ViT-S/14 checkpoint](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth) with its digest in [the archive manifest](archive.sha256). Its existing pretraining is external. All new learning uses simulation. The PyTorch forward pass in extract.py loads the frozen weights directly. Grayscale intensity is repeated across RGB with ImageNet normalization. The final 16 by 16 patch grid is averaged to 4 by 8 spatial cells. The two fixed baselines are normalized CLS and normalized mean patch descriptors.

All three learned heads use a 384 to 128 to 64 projection per cell with layer normalization and GELU. NetVLAD learns 16 soft assignments and residual centers, normalizes each cluster residual sum, then normalizes the 1,024-vector. The ordered control averages rows within columns, normalizes the eight column vectors and projects their concatenation to a normalized 256-vector. The terrain head uses the same construction with a learned scalar depth prediction per cell. Softmax over twice the predicted depth weights the rows in each column. The depth target is the area average of log(1 + range in metres) divided by 11, with sky assigned zero. No query depth is supplied during inference.

For each of 24 epochs draw two distinct variants for each of 1,152 station-heading cells. Use batches of 96 cells and symmetric cross-entropy on all cross-view cosines divided by 0.07. Suppress immediate neighboring headings at the same station from the negative pool. Add twice the smooth L1 depth loss with transition at 0.1 for the terrain model. Use AdamW, learning rate 0.001, weight decay 0.01 and identical variant sampling across heads. This tests a terrain-supervised pooling head. It does not fine-tune the transformer. NetVLAD here is a matched simulation-trained implementation, distinct from older Galatea checkpoints.

## Common-heading verification

Let C(y,l) be the query-gallery cosine at heading y and light l for a candidate station, normalized by the training scale for that descriptor. The scale averages within-frame cosine standard deviations over training sweeps. Let S(j) and h(j) be the score and yaw of skyline mode j among three [masked pose hypotheses](../marginal/measure_pose.py). The station log score is

    V(y) = mean_l exp(a C(y,l))
    K(j,y) proportional to exp(-wrapped_distance(y,h(j))^2 / (2 * 12^2))
    shared = log mean_j [exp(b S(j)) sum_y K(j,y) V(y)].

Normalize each kernel over headings. Angles are in degrees. This discrete Shared-Yaw variant couples the visual heading to the fitted skyline heading within each frame. Pitch and roll enter the skyline fit only. There is no single fixed yaw for an entire panorama and no learned relation between frames. A missing skyline gives the visual marginal alone. The independent control uses uniform heading weights. The rotated control shifts the kernel by 180 degrees. Only the skyline arm uses no appearance. Verification considers every candidate.

Aggregate frame log scores by sum divided by square root of group size, multiply by temperature factor t and apply softmax. Choose a from 0.5, 1, 2, 4, 8, b from 0.25, 0.5, 1, 2 and t from 0.125, 0.25, 0.5, 1, 2, 4 by minimum calibration panorama log loss. Inactive terms are zero. The two same-weight controls reuse the terrain Shared-Yaw settings. All top-score ties count as misses. Confidence and Brier use the full probability vector. Panoramas receive equal weight. Single-frame accuracy uses every photograph.

## Reproduction

In this directory run `python compare.py evaluate` and `python audit.py` with NumPy. Archived cosine matrices and masked pose scores suffice. The audit repeats calibration, checks file hashes, dimensions, station identities, counts and invariance under jointly rotating the two heading axes by 45 degrees.

Full regeneration needs the original Joshi terrain and photograph archive, PyTorch, NumPy, SciPy and OpenCV. Put dino.pth in contrast/. From dense/ run `python ../contrast/extract.py render 0 2 4 6` and repeat with encode replacing render. In contrast/ run `python learn.py train 0 2 4 6`, then `python compare.py fit`. After freezing the heads and scales, render and encode regions 1 3 5 7 15 16 17 and run `python learn.py score 1 3 5 7 15 16 17`. The stored hashes refer to this run. New runs may differ across hardware and serialization. The released .pt files contain the three small heads. The external backbone and raw scans are excluded.
