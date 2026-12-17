# Reproduction

From this directory with Python and NumPy run

```text
python inference.py
python audit.py
python check.py
```

This regenerates the result tables from the archived pose scores, boundaries, image matches and Galatea baseline scores. The SHA-256 check in audit.py requires the original bytes and line endings. The planned tie convention is called merged in summary.csv. Use strict for the headline and controls.csv for matched abstention handling across map variants. The paired table uses planned tie credit for the geometric comparator rows. The v1mean_global keys average the three historical seed accuracies. The fallback row uses NetVLAD only on rejected images. The permutation file reports upper-tail fractions under whole-station relabeling, a different null from paired sign flips.

The map arrays have shape 9 by 3600 by 3. The last axis is elevation angle in degrees, surface range in meters and height above the reference sphere in meters. Bearings increase clockwise from north. pose_grid.npz contains photo by station by yaw arrays. The two angle arrays pitch and roll refer to the combined solution. The correspondence file contains per-photo 96-ray records with named fields. Low-weight samples should be ignored. Camera poses are model estimates. Angles in the outputs are degrees.

## Rebuild the scores from the source data

The bundled maps, labels, NetVLAD and Shared-Yaw scores, and extracted observations suffice for the geometric fit. External inputs for rebuilding them include the Galatea Apollo archive on joshi, the earlier ApolloStudy score and label files, and the [PDS float elevation tile](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/sldem2015/tiles/float_img/). Raw imagery and full elevation rasters are excluded. The archived baseline scores come from the same Apollo 15 query ordering. No GPU is required.

Run in a fresh copy under Linux with Python, NumPy, OpenCV with SIFT, SciPy, rasterio, curl and GCC with OpenMP. The first four commands below can be skipped if using the archived maps and observations. The regional download requests 14 slices of 128 rows and verifies lengths. regional.log lists their run hashes. sldem.lbl describes the source. The LROC GeoTIFF was the archived NAC_DTM_APOLLO15.TIF v1.9. The code uses ~/apollo_bench/dtm, ~/apollo_bench/views_a15/views.json and ~/apollo_bench/img.

```bash
python regional.py
python cast.py near
python cast.py
python observe.py
g++ -O3 -ffast-math -march=native -fopenmp -shared -fPIC solver.cpp -o solver.so
export OMP_NUM_THREADS=8
python register.py
python compact.py
python synthetic.py
python lens.py
python inference.py
python audit.py
python check.py
```

Input SHA-256 values follow.

```text
adfc695c4cc5ccfc40db3fbed585f66259e60ab545c4d1451b20ebabb9725104  NAC_DTM_APOLLO15.TIF
42e82f0ca9fdaffde3b4ba0354bae1214d53ec8db86c5fe71736f412e8081c3d  sldem.npy
```

