# Reproduction

## Scores and predictions

From this folder with Python and NumPy installed, run

```bash
python evaluate.py
python diagnostics.py
```

The first command verifies the pre-scoring file hashes, validates counts and panorama consistency, and writes summary, paired, station_hits and predictions CSVs. The second reproduces the follow-up tests, including the ten-candidate control. No network, GPU or raw photographs are needed to reproduce the tables. Hashes cover the exact bytes of the three listed files, so preserve their original line endings.

The two *_scores.npz archives contain 261 by 108 similarity matrices, larger is better. labels.npz gives query ID, panorama, station, generator split and reference name, heading and station, in score order. *_profiles.npz contains detected boundaries (references first), threshold-based edges and the archived reference DEM profiles. image_hashes.json fingerprints all 477 image inputs. setup.sha256 records the local plan and extraction and scoring scripts. It is not an external registration. The benchmark had previously been audited.

### Key definitions

- v2nv and v2ot are the v2 NetVLAD and softmax-run backbones used in the LunarSim study. v1s0nv through v1s2nv are the three historical NetVLAD runs. v1mean averages per-frame hits across those seeds. zs is the zero-shot SALAD model.
- global ranks by the original aggregation head. literal and literal_tilt reuse the LunarSim 70-degree geometry and threshold on a resized central 4:3 crop. The crop is common to all visual descriptors, following the archived Galatea evaluator.
- All other methods use a 49-degree horizontal field of view. DESPINA's extract_skyline runs on the full square image at 256 pixels with a dark sky prior. Resample to 98 half-degree bearings and scale tangent elevation to the original matcher's focal length. Image features still use the 4:3 crop, with 20 bearing columns at 2.45-degree intervals. The four band weights are 10, 10, 6 and 4. The same 113 yaw hypotheses span −28 to +28 degrees with a discrete Gaussian prior of standard deviation 11 degrees.
- shared uses the original joint contour and patch score. corrected adds the previous least-squares pitch/roll fit for each relative yaw. This is the principal Apollo variant. In both, log-sum-exp combines the joint score over yaw. independent marginalizes the tilt-adjusted contour and visual scores separately, then sums the two results. bands omits contours. reverse reverses the direction of the visual yaw axis. dem replaces the reference contour with the archived DEM contour. No DEM fallback was required.
- macroR1 gives stations equal weight, macroPanR1 gives panoramas equal weight. R5 uses the top five views with duplicates of a station allowed. station_hits.csv contains counts, including fractional counts for averages across seeds. For v1mean the gained and lost columns are positive and negative parts of the per-query difference of seed means.
- The separate diagnostics script evaluates all 362,880 permutations of station identities and the 288 preserving three approximate Sun groups. The statistic is frame-weighted R@1. These one-sided tests against a station-assignment null differ from the two-sided paired sign flips testing score differences. No multiplicity adjustment was applied. Neither analysis treats individual photographs as independent trials.

## Rebuild from imagery on the original server

The original run used ~/galatea/horizon_study/apollo15 on the original server with the existing Galatea virtual environment. It requires the original ~/apollo_bench archive, including r2r_a15.pt, img and views_a15, the Galatea checkout and dependencies under ~/galatea/galatea-lunar-vpr, v2 seed-0 weights under ~/galatea/audit_exp/runs and three rft_netvlad checkpoints in ~/galatea/results_robust/runs. No raw photos, generative model weights or retrieval weights are bundled. Use the archived trusted PyTorch inputs only. Run in a fresh copy of the directory to retain the original scores.

```bash
source ~/galatea/venv/bin/activate
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=1 python extract_apollo.py
python compile_ops.py
OMP_NUM_THREADS=4 python rank.py
python evaluate.py
python diagnostics.py
```

To refresh membership before extraction, overlap.py uses ~/despina/runs/main/train_set/meta_shard*.json and the Apollo archive. The included overlap.json is the prior audit's join. The 49-degree compiler changes the number of bearings from 140 to 98, the upper interior limit from 138 to 96 and the center from 69.5 to 48.5. The original two 70-degree kernels remain available for the direct transfer test.

The DESPINA metrics.py file matches the local checkout at 157aec6b60d39cba9e7401f4840864c4f3679849 and is distributed with DESPINA-LICENSE.txt. The baseline setup follows the [Galatea Apollo evaluator](https://github.com/RaunakDune/galatea-lunar-vpr/blob/d05a8a226ce934e3440b38ce855b029fe26591e5/src/apollo/apollo_r2r.py).
