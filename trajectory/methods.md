# Shared orientation integral

Each station supplies one 3,600-sample skyline in degrees. The masked observations, candidate sets, six scoring indices, minimum mean edge confidence of 0.1 and track acceptance rules come from the [previous study](../persistent/methods.md). The synthetic test uses the same renderer and new seeds and centers, with world-fixed texture. No data from the shifted arm enter this study. The terrain patches are new draws from the same orbital product.

## Camera geometry

Let C_i map camera coordinates into the world. For column rays the track matrix U_ij = C_i^T C_j takes rays in camera j to camera i. The feature matcher fits row vectors x_i U_ij = x_j, which gives this same convention. Within a connected run, let T_j be the accumulated rotation from camera j into the first camera. For the first usable frame a the solver maps the unit ray q from frame j to

    v = R T_a^T T_j q.

Here R is the unknown world orientation of camera a. The ray before normalization is (u - 255.5, 255.5 - y, focal length). A missing visual edge separates runs. Each run has a separate orientation integral, with the same station across runs. The gyro and exact controls span the whole sequence. The visual experiment uses every intervening photograph to estimate motion. No imagery or sensor readings are synthesized for Apollo.

For each transformed ray, e is the linearly interpolated candidate horizon at atan2(v_x,v_z) minus asin(v_y), in degrees. Each view contributes 32 times a weighted mean of two terms.

* Elevation agreement has weight 0.75. It mixes Cauchy kernels of scales 0.25 and 0.8 degrees with proportions 0.65 and 0.35.
* Shape agreement has weight 0.25. It uses a Cauchy kernel of scale 0.2 degrees on the difference between residuals four samples apart.

Elevation weights are normalized edge confidence and shape weights are normalized products of edge confidences. Empty terms contribute zero.

## Numerical approximation

For each station and run, add the view scores and subtract half the squared standardized pitch and roll of the first usable camera. The pitch center is -12 degrees with scale 9 degrees and the roll center is zero with scale 6 degrees. Call the result F. The log evidence is approximated by log mean exp(b F) across orientation samples. Sum these log evidences over runs and apply the fitted multiplier to obtain station logits under a uniform station prior. An empty panorama has equal logits, and all ties for first count as failures.

This is a generalized Bayesian score using a bounded similarity function. It is an approximation to continuous orientation integration. In particular the tilt penalty is tempered along with the score. Heading has 720 equally spaced samples over the full circle. At each heading, six robust linearized updates estimate a common pitch and roll, ignoring the terrain slope in the updates. Starting at (-12,0) degrees they use progressively smaller residual scales and a small ridge penalty. The final scores use the full nonlinear perspective model on a 3 by 3 midpoint grid over a 1.2 by 2.4 degree box around that solution. This local quadrature can miss other tilt modes. No integration over trajectory error, translation or terrain uncertainty is included. The pilot refinement uses 1,440 headings and a 5 by 5 grid over the same box.

The pilot uses b=1 and output multiplier 1/sqrt(6). Simulation training compares b in [0.125,0.25,0.5,1,2] at that multiplier. A separate calibration block selects the multiplier from [0.125,0.25,0.5,1,2,4]. Both minimize mean true-station log loss. The fitted shared model uses b=1 and multiplier 0.25. Independent views use b=2 and multiplier 0.5. Parameter indices in config.json are zero based.

## Reproduction

From trajectory/ run python evaluate.py, python audit.py and python transfer.py with NumPy and Python 3.11+. The replay checks the frozen files and calibration, regenerates ray packs and checks the previous solver scores. int files hold log integrals per station and candidate score weight. meta files hold the previous scores, run keys and labels. The pilot and development data use blocks 0 through 6 from persistent/. Blocks 7 through 10 are archived here. For rendering from the original LOLA data run python ../trajectory/fresh.py 7 8 9 10 from dense/ on the rendering host.

To recompute the integrals, run python pack.py MODE BLOCKS with space-separated numeric block IDs. Use single on all blocks, perfect on 3-10, dense on 0-2, 7-10 and 15-17, fusion4 on 0-2 and 7-10. On Linux build with

    g++ -std=c++17 -O3 -fopenmp -shared -fPIC integrate.cpp -o integrate.so

Then run python run.py 7perfect 7fusion4 7dense 7single and similarly for the other packed inputs. For the finer pilot copy rays3perfect.npz to rays3perfectfine.npz, do likewise for single, and run python run.py 3perfectfine 3singlefine. Recompute in a separate copy since regenerated archives may differ in byte representation from the freeze. The fit command is python evaluate.py fit.
