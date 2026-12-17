# Do film crosses influence retrieval?

We removed pixels at the expected positions of the film crosses **after** calibration. Eight station predictions changed across 353 photographs. On each mission one correct match became a miss and one miss became a correct match.

| Input | Apollo 16 | Apollo 17 |
|---|---:|---:|
| Original rectified scan | 49/143 | 158/210 |
| Crosses masked | 49/143 | 158/210 |
| Same masks shifted right | 52/143 | 158/210 |

These results give little evidence that visible crosses explain the retrieval gains. The small rise with shifted masks on Apollo 16 illustrates that inpainting can change the skyline.

We also tested every available original scan using the image center and a single scale of 50.6 pixels/mm estimated on Apollo 17. This removes the need to detect marks in each image. It still uses a scale derived from film marks, and Apollo 17 contributed to its estimation.

| Available scans | Processed input | Original at common scale |
|---|---:|---:|
| Apollo 16, grid accepted | 42/143 | 49/143 |
| Apollo 16, grid rejected | 7/31 | 10/31 |
| Apollo 17, grid accepted | 121/210 | 157/210 |
| Apollo 17, grid rejected | 26/50 | 39/50 |

The original scan and its scale together help even on frames that failed grid fitting. Differences in scan content and processing remain possible explanations. These comparisons exclude photographs without original scans.

## New DESPINA views outside Apollo

Each row has 24 queries from 12 positions. A random station guess gives two expected hits. All methods see the same 12 candidate sites and receive no query pose.

| Reference map | DESPINA, fixed attitude | DESPINA, Apollo solver | Shaded, Apollo solver | Supplied contour, Apollo solver | DESPINA, zero-roll model |
|---|---:|---:|---:|---:|---:|
| Generation map | 6 | 9 | 11 | 10 | 16 |
| Candidate centers displaced 100 m | 4 | 10 | 10 | 10 | 14 |
| Smoothed elevations | 8 | 9 | 9 | 10 | 13 |
| LOLA only | 4 | 8 | 10 | 10 | 16 |

The Apollo solver identified four sites under the first condition and five under the second. Only one site was correct in both. On the generation map all nine correct stations also had heading error within 5°. The median absolute difference between extracted and supplied contours was 0.61 pixels over 2,135 usable bins. The supplied contour is a diagnostic input, not an upper bound on retrieval.

### An exploratory camera model

After seeing the low supplied-contour score, we tested the renderer's additive elevation model with roll fixed to zero. For column offset x, image row y and focal length f, the observed elevation is atan((255.5 − y) / √(f² + x²)). For each candidate and heading, subtract these elevations from the map elevations at the corresponding bearings. The weighted mean difference estimates pitch. Rank by the weighted variance of the differences, which is the least-squares residual after fitting that single offset.

This model got 16/24 diffusion images, 22/24 shaded images and 22/24 supplied contours correct on the generation map. It matched both diffusion images at five sites. It also changes smoothing, the loss function and pose priors. The comparison cannot isolate the effect of the camera model. Zero roll is known in simulation and generally unknown on Apollo film.

Small bright features appear in the sky of some generated images. Applying a 7 × 7 median filter before extraction changed three Apollo-solver decisions (still 9/24) and one zero-roll decision (17/24). Filtering also alters terrain edges. This post hoc check cannot exclude all generated artifacts.

### Four additional regions

We kept both solvers fixed and sampled 12 more positions per region with seed 17122027. Each query competes against the 12 positions in its region. Each site has one pose and two Sun directions. These are shaded DESPINA ray casts without diffusion, using the generation map for retrieval.

| Center at 12° N | Apollo solver | Zero-roll model |
|---|---:|---:|
| 50° E | 8/24 | 13/24 |
| 57° E | 0/24 | 24/24 |
| 73° E | 10/24 | 24/24 |
| 84° E | 5/24 | 24/24 |
| Total | 23/96 | 85/96 |

The result varies by region. All five regions lie along one latitude band. These simulations share the renderer, known zero roll and map information, so the results do not establish accuracy on new real photographs or superiority to NetVLAD. A field test would need independent camera poses, nonzero roll and a map derived separately from the query imagery.

## How the test works

**Film.** The [Apollo calibration](../apollo17/README.md) fits a 5 × 5 grid to a scan. With that transform fixed, we painted over the 25 expected cross positions in the 512-pixel rectified frame using OpenCV Telea inpainting. The arms extend 12 pixels from each center and 22 at the middle mark. The placebo shifts every mask 35 pixels right. We verified that extraction before masking reproduced the archived contours. The intervention may obscure terrain or leave traces of a mark. It tests sensitivity to the marked pixels after rectification. It cannot measure the benefit of the calibration transform itself.

**New views.** Seed 17122026 selects twelve centers at least 3 km apart inside a 28 × 14 km rectangle around 12° N, 65° E. The region was chosen for distance from Apollo. Only the positions inside it and the camera poses were randomized. We used a local equirectangular approximation, uniform headings and pitches between −14° and −5°, zero roll, 49° horizontal field of view and a 1.6 m eye height. The regional [SLDEM2015 tile](https://pgda.gsfc.nasa.gov/products/54) has 512 pixels per degree. Interpolation onto a 30 m grid adds no terrain detail. Rendering stops at 12.5 km and includes lunar curvature.

[DESPINA](https://github.com/RaunakDune/despina-implementation-update) conditions the generator on depth and soft edges from each shaded render. The two images at each site share a pose. Sun azimuth changes from 110° to 290° at 20° elevation and the diffusion seed changes too. This does not isolate lighting. We used the hilly terrain prompt, 512 × 512 output, 14 steps and the existing lora_noff, cn_depth and cn_softedge weights. No film grid or Apollo photograph was supplied at inference. [Manifest counts and code hashes](catalog.json) cover 1,277 training and 284 validation entries, all Apollo. Using [LROC lander coordinates](https://lroc.im-ldi.com/data/support/downloads/2016_LROC_Coordinates_of_Human_Features.pdf) and a 1,737.4 km radius, the closest site to any of the six landers is 1,014 km away. This checks geographic separation from Apollo. The orbital maps are existing datasets and the base model's training coverage is unknown.

**Retrieval.** For each of 12 candidate centers we sampled a full horizon every 0.1° with 10 m range steps. The [Apollo solver](../TerrainPose/solver.cpp) searches 720 headings and fits pitch and roll. It receives a contour, focal length and all candidate profiles. Query position, heading and pitch are withheld from the search. The fixed control uses −12° pitch and zero roll. DESPINA adds pitch to ray elevations, whereas the solver rotates the camera rays. Even the rendered contour control has sampling and projection differences.

The displaced map shifts each candidate by 100 m in a seeded random direction. The smoothed map uses a Gaussian with 120 m standard deviation. The [LOLA-only map](https://pds-geosciences.wustl.edu/lro/lro-l-lola-3-rdr-v1/lrolol_1xxx/data/lola_gdr/cylindrical/img/ldem_256_00n_90n_000_180.lbl) has 256 pixels per degree. Its heights differ from the generation grid by a median of 4.89 m. Both products use LOLA measurements. This tests sensitivity to the map product with shared source observations.

## Reproduction

Run `python score.py` and `python projection.py` here with NumPy. Station ties and mean contour confidence below 0.1 count as misses. The optional permutation diagnostic shuffles the twelve labels 100,000 times, keeping paired views together. It assumes exchangeable site labels, ignores spatial correlations and has no multiple-comparison correction.

To rebuild from scans, complete the [Apollo workflow](../apollo16/METHODS.md) for each mission. Run `python ../transfer/mark_test.py` and `python ../transfer/all_scans.py` in each mission directory. Copy mark_test.npz and all_scans.npz here as marks16.npz and raw16.npz or their Apollo 17 counterparts.

To generate a new run, use a clean transfer directory with the DESPINA checkout, models and train_set manifests under ~/despina as in synth.py. Use Linux, curl, GCC, SciPy, OpenCV and the DESPINA generation environment. Run the following here with two assigned GPUs. The generator resumes existing PNG files, so use an empty output directory when changing inputs. Diffusion outputs can vary by environment.

```sh
python catalog.py
python regional.py
python synth.py
python lola.py
g++ -O3 -fPIC -shared -fopenmp ../TerrainPose/solver.cpp -o solver.so
python retrieve.py --maps
python retrieve.py
python speckle.py
python regions.py
python score.py
python projection.py
```
