# Reproduction

## Recompute all reported metrics locally

From this directory, run `python evaluate.py` with NumPy installed. This uses archived top-five predictions and ground truth only. The output is in results/summary.csv, results/terrain.csv and results/paired.csv. Run `python verify.py` to check the protocol fingerprints, an algebraic identity, selected counts and repeated controls, and to rebuild the tables with NumPy alone. Files in predictions, tilted, perturbed and level contain integer reference indices, poses (gallery first), and illumination names for scoring. Each run is a separate closed gallery. In the two tilt archives, "tilted" is the initial test and "perturbed" repeats that test with additional methods. "level" contains the unwarped control for that follow-up.

The pre-scoring plan and core files are fingerprinted in protocol.sha256. The plan is a local record. The extraction script gained a separate NetVLAD-patch mode after primary extraction started. Its default path computes the same model outputs. The later tilt follow-up is exploratory. The source files for export, development, tilt and rendering have been formatted for readability. Run from a clean directory when changing model weights or settings because extraction and matching reuse cached files by seed.

## Regenerate from images

The actual run used the Galatea installation on joshi, Linux, GCC 11.5, two Tesla P40s (physical 1 and 2), Torch 2.5.1+cu124, NumPy 2.4.6, SciPy 1.17.1 and Pillow 12.3.0. Use the existing Galatea environment plus threadpoolctl and OpenCV. Scripts assume ~/galatea/galatea-lunar-vpr, ~/galatea/data_v2, ~/galatea/audit_exp/runs and a study directory directly under ~/galatea. The public [Galatea tree](https://github.com/RaunakDune/galatea-lunar-vpr/tree/336aba3ea752fec6cb03dff03dda772742e1a3e3) supplies the source. The server's simulator differs only by an explanatory comment from that version. The two seed-0 fine-tuned checkpoints, original v2 images, external dependencies and model weights are not in this archive. The archived server data_v2 folders use val/t901 and test/t1001 through test/t1003. render_extra.py copies the original renderer and removes the second local albedo factor for additional terrains. No changes to the Galatea checkout are required.

The following serial reproduction uses only one visible GPU per extraction. Set GPU to an available device. The 0 and 1 arguments select disjoint scene lists, not GPU indices. The original run processed these lists concurrently on separate devices. The standalone tilt run writes both the tilt predictions and the cached features for fit_tilt.py.

```bash
set -e
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
GPU=1
export CUDA_VISIBLE_DEVICES=-1
seeds="901 2101 2102 2103 2104 1001 1002 1003 3101 3102 3103 3104 3105 3106 3107 3108"
python render_extra.py
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC ridge.cpp -o ridge.so
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC attitude.cpp -o attitude.so
for half in 0 1
do
    CUDA_VISIBLE_DEVICES=$GPU python features.py "$half"
    CUDA_VISIBLE_DEVICES=$GPU python features.py "$half" --nv
done
python match.py $seeds
python controls.py $seeds
python export.py
for half in 0 1
do
    CUDA_VISIBLE_DEVICES=$GPU python tilt.py "$half"
done
python fit_tilt.py 1001 1002 1003
python evaluate.py
```

## Checkpoint SHA-256

```text
cd4e35b26b9b5742de60a92a02aea476415e2431527e5d0c535a553e4cdd4971  ft1e-4_v2_lam0_s0/backbone_ft.pt
94c2209a268981320abe390b9983862596989397f99fbc2aa7144a38c0f84dab  ft1e-4_v2_netvlad_s0/backbone_ft.pt
6a6ff1dc84d5868b501cde8b1c23bdf2e860e38dfc9059bf687b24f98f966aa6  ft1e-4_v2_lam0_s0/head.pt
3755a53d43a47bed013406beb79e59e8abbfc10e365f265e9a024fef05a93912  ft1e-4_v2_netvlad_s0/head.pt
6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada  weights/dino_salad.ckpt
```

## Result keys

- v2nv, v2ot, zs denote fine-tuned NetVLAD, the fine-tuned softmax endpoint and zero-shot SALAD. vote adds the previous gallery-neighbor rule to NetVLAD. The neighbor weight is 0.25 with temperature 0.1.
- rms and h are minimum contour RMS discrepancy and the robust contour score. ground uses the four visual bands only. indep lets contour and visual evidence rotate separately. shared couples both via one yaw.
- An n prefix on matching variants changes to the NetVLAD backbone. The suffix 10 restricts matching to the ten best NetVLAD candidates. All other matching variants search the full gallery.
- nfree gives the contour and each band a separate rotation. nzero fixes yaw at zero. nmax replaces log summation by maximization including the yaw prior. nreversed flips the direction of all band shifts. nbias moves the extracted query boundary down four pixels. nparallax uses the restricted lateral-translation model. corrected and ncorrected estimate tilt from the contour residual.
- r1 and r5 are percentages with at least one positive among the top one or five, at the distance indicated and under 60 degrees yaw error. C0 through C6 and hard_C256 use R@1 at 10 m. all7 requires success at the same query pose under every illumination, allowing different correct references.


