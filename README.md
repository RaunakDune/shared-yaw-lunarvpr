# Shared-Yaw · Lunar visual place recognition

A change in camera heading moves the skyline and the ground in the same direction. Shared-Yaw scores an image pair by asking how well one rotation explains both. The repository also contains a terrain matcher for photographs taken where no reference camera has been.

## Results

[Galatea2 when the Sun has moved](moved_sun/README.md) between two visits was tested on 198 new simulated stations in the Artemis candidate regions, with six documentation photographs each. Galatea2 identified 79.4% of them. Two more networks, trained on photographs taken under two different Suns, raised this to 81.4% (+0.9 to +3.3 points). The networks of the last study with numbers fitted again reached 78.2%. On known Apollo film the number of identified stations did not change clearly and the log loss rose by 0.11 bits. All four planned comparisons were supported, but the gain is small, and photographs still fail most often where the Sun has turned far.

[Close ground under a moving polar Sun](polar_light/README.md) repairs much of the harm that training on simulation had done to the image networks of Galatea2. In 81% of the earlier training pairs the Sun had turned by less than 30 degrees between the two visits. With close ground under Suns from every direction added, the new networks found 44% of the places on two sets of real photographs that no study here had used, against 29% and 31% before. On 66 simulated stations in the Artemis candidate regions the share stayed at 75%. All four planned comparisons were supported. On the older laboratory pictures published SALAD is still ahead, 78% against 72%.

[A more cautious image score](cautious/README.md) makes Galatea2 less sure of itself on photographs that differ from its training. On unused Apollo photographs taken between two stations, where no known station is right, the old score gave one of them a chance of 86% and the new one 46%. On known film the log loss fell and the number of correct stations stayed the same. On 66 new simulated places in the Artemis candidate regions Galatea2 identified 84% with either score, against 55% for terrain alone. Two of four planned comparisons were supported.

[Galatea2 on Mars](mars/README.md), without any training there, found the earlier panorama in 35 of 41 places that the Curiosity rover came back to, against 25 for the published image network. The skyline part does not work under a bright sky. This was a first look without a frozen plan.

[Galatea2](galatea2/README.md) joins the terrain matcher with photographs from an earlier visit. Its image network is trained on simulated photographs with equipment, footprints, film and views without sky. From six documentation photographs it identified 84% of 132 new simulated places, against 56% for terrain alone and 65% for the pipeline of the last study. On 46 sets of Apollo documentation photographs that the last study had already scored, the share was 38%, against 22% for terrain. Most of that gain comes from a rule that recognizes photographs without sky, which alone reaches 34%. On 60 Apollo panoramas it identified 50, as many as terrain alone.

[Terrain and earlier photographs together](revisit/README.md) identified 127 of 132 new simulated places from six photographs, against 92 for terrain alone and 122 for photographs alone. When only half of the places had been photographed before, the counts were 112, 92 and 66. The image network is SALAD tuned on simulated pairs of visits. On Apollo film the combination gained nothing over terrain.

[Unused Apollo film](new_film/README.md) did not confirm the gain of the matcher for missing relief by the rule set before the test. On 47 sets of documentation photographs the chance to identify the station from six photographs was 27% with missing relief, 21% without it and 21% for the older matcher, and the intervals of both differences include zero. With all photographs the counts were 16, 11 and 9. More than half of these photographs show no sky.

[Relief missing from the map](hidden_ground/README.md) can only raise the horizon. A matcher that averages over how rough this relief is identified 91 of 132 new simulated places from six photographs taken 0.7 to 1.2 m above the ground, against 83 for the matcher of the last study. On drives of single photographs the counts were 96 and 97. On 89 Apollo panoramas that earlier studies had scored it identified 76 from six photographs, against 63 both for the older matcher and for the same program without the missing relief. The Chandrayaan-3 landing site moved from rank 94 to 9 of 201, but it did so without the missing relief as well. The landing sites of Surveyor 3 and 7 were not identified.

[Low Sun at the Artemis candidate regions](south_pole/README.md) leaves much of the skyline dark. A matcher that expects the edge of the sunlit ground, with a Sun network trained on polar light, identified 121 of 132 new simulated places from six photographs with sparse links, against 96 for the matcher of the last study. With all links it identified 123 and the soft solver 105. On eight real Chang'e 3 panoramas, with all their views, it ranked the landing site first or second of 201 places. On 19 single photographs from Chandrayaan-3 it did no better than guessing. In at least five of them relief less than 40 m away, which the map lacks, forms the horizon.

[A heading from the Sun's direction](sun_heading/README.md) joins views that image matches leave apart. On fresh simulated mare with sparse links it raised recognition from 93 to 100 of 110. On eight Apollo 12 panoramas that no study here had scored, the search without the Sun identified 5 and the search with it 3. On film the network bends its headings toward the Sun by up to about 14 degrees. Image rotations show this without a map, and correcting it lowers the median heading error at Apollo 12 from 9.4 to 2.5 degrees.

[Craters and slopes near the camera](flat_sites/README.md) help to identify flat sites on simulated mare. With the camera position searched within 60 m, a new matcher identified 103 of 110 fresh panoramas, against 91 without ground nearer than 500 m and 95 at the listed coordinate. On the flat sites of Apollo 11 and 12 it identified 4 of 12, against 3 at the listed coordinate, so the gain has not been shown on film. On known Apollo 15 to 17 film it identified 48/52.

[The main Apollo results with the measured focal length](measured_focal/README.md) replace a value that was about 6% too short. The terrain solver now identifies 594 of 1,184 Apollo 15 to 17 photographs against 505 before. On masked panoramas the skyline score rose from 42/52 to 46/52, while the pose graph and the robust bundle stayed at 48/52, so their advantage over the skyline is no longer supported. On 29 panoramas from Apollo 11 to 17 that no map-based study here had scored, the trajectory filter identified 15 and the soft solver 17.

[A camera carried off the turning axis](camera_offset/README.md) and a focal length 6% too short together explain why Apollo rotations did not close. On new film from Apollo 11, 12 and 14, seven complete turns exceeded 360 degrees by a median of 1.8 degrees with both corrected, against 41.6 before. With the corrected links the trajectory filter scored 45/52 on masked Apollo 15 to 17 panoramas against 40/52 for the soft solver. On fresh polar simulations it scored 175/288 against 184/288. Apollo results in the entries below use the old focal length.

[A filter over uncertain camera motion](uncertain_motion/README.md) scored 172/288 on fresh south polar simulations and 35/52 on masked Apollo panoramas, against 176/288 and 37/52 for the refitted soft solver. A later check found that image rotations on Apollo exceed a full turn by 24 to 51 degrees in all 14 panoramas whose links form a complete ring.

[Shared camera trajectory integration](trajectory/README.md) recovered six of nine lost pilot fixes with exact rotations. On fresh south polar simulations it scored 59/96 with exact rotations and 58/96 with fusion, against 63/96 for the previous solver. On masked Apollo panoramas, enforcing the measured visual trajectory reduced recognition from 36/52 to 9/52.

[Persistent terrain and multi-rate tracking](persistent/README.md) reduced median simulated rotation error from 1.33° to 0.78° below 1° solar elevation. Gyro, fused and exact relative rotations gave identical station decisions on all 96 sweeps. Each scored 57/96 against 66/96 with skylines alone. Dense visual tracking scored 36/52 on masked Apollo panoramas against 37/52 with skylines alone.

[Two-station verification with image-measured camera rotations](verify/README.md) confirmed 13 of 52 masked Apollo panoramas, with 11 correct. Tracking through intermediate photographs required 17.75 images on average. With six images alone the method issued no fixes. Neither subdegree south polar simulation set had complete visual rotation chains.

[Terrain prediction and a withheld confirmation view](confirm/README.md) produced five correct fixes in 52 masked Apollo attempts and thirteen in 144 new south polar simulations. No wrong fix passed, but coverage stayed below 10% on both tests. Illumination helped predict overall visibility more than it helped choose a specific view.

[Active sensing and abstention](visibility/README.md) gave 25 correct fixes and six errors in 52 Apollo attempts. Below 1 degree of Sun elevation, the system gave 14 correct fixes and nine errors in 144 simulated south polar sweeps. Waiting until frame six reduced the polar errors to one while retaining 12 correct fixes in an exploratory replay.

[Surface orientation and solar geometry](orientation/README.md) improved recognition on simulated polar sweeps from 99/144 to 109/144. At 1 degree Sun elevation both methods scored 29/48. On masked Apollo photographs the joint model scored 39/52 versus 41/52 for skyline and 48/52 for the robust bundle.

[Cast shadows and gradient polarity](cast_shadow/README.md) identified 43/52 masked Apollo panoramas with the skyline score. Local shading alone and displaced shadows gave identical station choices. Signed gradients recovered the simulated Sun's azimuth in 29/48 cases versus 11/48 for unsigned gradients. The masked robust bundle remained ahead at 48/52.

[Multiscale unbalanced transport](morph_ot/README.md) identified 42/52 masked Apollo panoramas with the skyline score, versus 41/52 for skyline alone. Balanced transport and reflected terrain made the same correction. On simulation, the full model recovered the closest solar azimuth bin on 26/48 sweeps given the true site.

[Robust geographic evidence](robust_evidence/README.md) found that heavy-tailed errors improved the fit to masked Apollo observations. The simulation-trained spatial model assigned zero weight to map relief. Its forced-signal control gained 0.065 bits per panorama over uniform guessing, with a station bootstrap interval spanning zero.

[Short-baseline terrain observability](relief_limits/README.md) separates relief sensitivity from geographic recognition. A local model predicted much stronger station discrimination than the masked Apollo observations supported. The accompanying stereo simulation measures how target range and camera separation affect recovery.

[Joint camera and terrain bundle adjustment](joint_gp/README.md) slightly reduced simulated pose errors. Forced terrain scoring and a fresh skyline search with corrected rotations both preserved all masked Apollo station decisions, including the robust bundle's 48/52.

[Ground-constrained Bayesian inverse depth](ground_gp/README.md) predicted 78.3% of held-out Apollo bearings within tolerance versus 83.1% for flat ground. Adding its terrain scores reduced robust bundle recognition from 48 to 46 of 52 panoramas.

[Triangulated terrain relief](structure/README.md) preserved all 46/52 masked pivot decisions that were correct and fixed none of the errors. Adding relief to the robust bundle reduced recognition from 48 to 47. A flat-ground model predicted the final observation of a track more often than unconstrained triangulation.

[Five-viewpoint acquisition](coverage/README.md) reduced simulated sweeps without visible sampled landmarks from 16 to 9 of 48. Dense learned weighting identified 42/52 masked Apollo panoramas versus 43/52 for skyline alone.

[Independent distant and near-field matchers](dual/README.md) identified 42/52 masked Apollo panoramas with simulation-calibrated gating and 41/52 with both stages active. The skyline baseline identified 43/52.

[Range-aware landmark learning](range_learning/README.md) improved simulated near-field shortlist recall with range weighting alone. The full reconstruction model identified 41/52 masked Apollo panoramas versus 43/52 for the skyline baseline.

[Joint metric reprojection](metric_reprojection/README.md) tied the skyline baseline at 43/52 masked Apollo panoramas. Mean horizontal error on 48 held-out simulated sweeps was 33.30 m versus 33.06 m at the station center.

[Dense geometric learning](dense_learning/README.md) tied its matched skyline control at 43/52 masked Apollo panoramas. Differentiable shading improved some simulated geometry estimates but did not establish a station recognition advantage.

[Terrain-conditioned contrastive retrieval](contrast/README.md) identified 42/52 masked Apollo panoramas with Shared-Yaw, tying skyline alone and verified NetVLAD. Verified DINOv2 identified 44/52. Removing the shared heading constraint left every terrain-head station choice unchanged.

[Decoder-based frame planning](decoder_design/README.md) identified 37/52 masked Apollo panoramas with six frames and 43/52 with eight. Terrain improved score forecasts, but their average within-panorama correlation with realized loss was only 0.092.

[Finite-horizon planning](horizon_design/README.md) identified 34/52 masked Apollo panoramas from six frames versus 41/52 for greedy selection. In matched terrain simulations, saving a move for the last look improved the use of a limited travel budget.

[Robust active localization](robust_active/README.md) identified 41/52 masked Apollo panoramas with six frames, tying farthest spacing. A movement penalty calibrated on simulation exceeded its travel target on Apollo terrain.

[Active view selection](active/README.md) identified 35/52 masked Apollo panoramas from six photographs. Spreading six photographs around the sweep identified 41/52. Simulated movement added little over choosing a new heading.

[Geographic observability](observability/README.md) placed five of six masked pivot errors in the most ambiguous quarter of station pairs. The pivot recovered 24/52 stations from centered quarter sequences and 46/52 from full panoramas.

[Counterfactual predictive evidence](counterfactual/README.md) preserved all 52 Apollo station choices. A control with zero station evidence predicted which image match improved almost as often as the full model.

[Three-way selective refinement](threeway/README.md) identified more reliable simulated camera offsets. It scored 45/52 on masked Apollo panoramas, one below the pivot baseline.

[Cross-view position fitting](crossview/README.md) improved held-out image agreement at the true station. The continuous estimator identified 44/52 masked Apollo panoramas, compared with 46/52 for the pivot baseline.

[Dense lunar neighborhoods](neighborhoods/README.md) cover 144 stations in 12 non-Apollo NAC terrain models. Distance conditioning identified 75/144 held-out synthetic panoramas and preserved all 46/52 correct Apollo decisions.

[Marginalized rendering and geographic hard negatives](discriminate/README.md) reached 48/48 on held-out simulation and 45/52 on masked Apollo panoramas. The median selected competitor was 4.02 km away during calibration and 0.60 km away on Apollo.

[Joint inverse rendering](inverse/README.md) identified 45/52 masked Apollo panoramas compared with 46/52 for independent pivot localization. Fitting the Sun and attitude improved image agreement at both correct and competing stations.

[Distant skyline landmarks](distant/README.md) gave 45/52 correct with explicit terrain visibility and 46/52 with independent pivot localization. A separate heading search recognized 8/52 using distant landmarks and 11/52 using all ranges.

[Geographic validation](geoval/README.md) found 49/52 correct with the original graph, 48/52 after excluding other panoramas at the query station and 46/52 with a 1 km exclusion. At 1 km both original and fiducial-masked graphs made the same choices as independent localization.

[Masked multiview comparison](marginal/README.md) found 48/52 correct Apollo panoramas for both the pose graph and robust bundle. Summing over camera attitudes and selecting the best path both reached 44/52.

[Terrain landmarks under changing sunlight](semantic/README.md) identified 36/52 fiducial-masked Apollo panoramas. Skyline plus depth boundaries reached 40/52, but reflected terrain gave similar results.

[Appearance-conditioned landmark discovery](appearance/README.md) identified 47/52 Apollo panoramas. Removing two nearby matches from a single Apollo 15 image pair erased the only gain over independent camera proposals.

[Global landmark discovery](discovery/README.md) recognized 48/48 complete simulated sweeps and 44/52 Apollo panoramas. The added evidence favored the correct station in 22 of 44 informative Apollo comparisons.

[Unbalanced landmark transport](association/README.md) changed the preferred landmark for 11 of 11,342 Apollo observations. It matched the graph at 48/52 panoramas and missed one correction made by the earlier robust bundle.

[Continuous bundle adjustment](continuous/README.md) reduced median bearing error from 0.681° to 0.223° on 278 withheld tracks with three or more views. Apollo 17 supplied 234 of these. Fitting shared landmarks with fixed or moving cameras gave identical station decisions (49/52).

[Geographic pose graph](geograph/README.md) identified 49/52 Apollo panoramas versus 46/52 independently. A single message pass identified 50/52. The graph used other panoramas from the same mission, with no station labels supplied to the solver.

[Joint near and distant terrain](metric/README.md) recovered the distance between station centers within a factor of two on 192/464 directed comparisons versus 31/464 for flat ground. It tied the pivot model at 46/52 panoramas and worsened confidence scores. Station centers are proxies for camera positions.

[Resolution and multi-baseline geometry](multibase/README.md) identified 47/52 panoramas with native NAC maps for all three missions. Coarsening those maps to 50 m with fixed weights gave the same station decisions. Cross-sweep matches failed a separate scale check.

[Joint landmark and DEM fitting](surface_ba/README.md) reduced median relative range error from 65% to 42% on simulated panoramas compared with flat ground. Both methods identified 48/48 simulated and 46/52 Apollo panoramas.

[Pivot bundle adjustment](pivot_ba/README.md) reduced median held-out bearing error from 0.376° to 0.282° across 52 Apollo panoramas. All station predictions remained unchanged, with 46 correct.

The [elevation and joint adjustment study](adjustment/README.md) found smaller elevation bias with upper-half image features in all 28 eligible paired sweeps. Joint adjustment identified 46 of 52 Apollo panoramas. Searching the same observer positions without linking camera rotations identified 47.

The [reconstructed horizon study](spectral/README.md) registered overlapping photographs and matched the resulting profiles by circular correlation. Using all available frames, it identified 11 of 52 panoramas compared with 46 for independent score pooling. The report includes example reconstructions and the tests of rotation invariance.

For [panorama localization](panorama/README.md), twelve evenly spaced views per sweep identified 46 of 52 Apollo panoramas with shared position and lighting. Pooling individual scores identified 45, and sharing position alone identified 46. Each panorama supplied one decision. The table below reports individual-image results.

| Experiment | Comparison | Station or place Recall@1 |
|---|---|---:|
| [LunarSim v2](HorizonStudy/README.md), 8,400 queries | NetVLAD → Shared-Yaw on the same backbone | 78.92% → 88.99% |
| [Apollo 15](ApolloStudy/README.md), 261 photographs | NetVLAD → Shared-Yaw on the same three v1 backbones | 20.56% → 14.30% |
| [Apollo 15](TerrainPose/README.md), same photographs | Local terrain → local and regional terrain with fitted attitude | 13.03% → 43.30% |
| [Apollo 16](apollo16/README.md), 348 photographs | Processed scans → film calibration where available | 24.71% → 26.72% |
| [Apollo 17](apollo17/README.md), 575 photographs | Processed scans → film calibration where available | 45.57% → 52.00% |

The simulation uses a 10 m distance threshold and a 60° heading threshold. Apollo scores use the station of the first match, with nine candidate sites on Apollo 15 and eleven each on Apollo 16 and 17. The terrain scores count abstentions as misses. The Apollo 15 terrain experiment changes the map as well as the estimator.

## What transferred to Apollo?

Shared-Yaw worked well in simulation. On Apollo 15, distant mountains frequently extended beyond the local terrain map used to generate the reference images. Extending the map changed the predicted skyline at 81% of bearings. The terrain solver searches 720 headings at each station and fits pitch and roll against visible ridges.

The Apollo 17 test used the same solver. We could fit the film grid on 210 of the 575 photographs. On these 210, rectification gave 158 correct stations compared with 121 using the processed scans. A common scale estimated from the crosses gave 157 correct stations. The source scan and its scale account for most of the observed difference.

On Apollo 16, the joint solver got 49 of 143 calibrated frames right. A local skyline feature matcher got 50. The [cross-mission comparison](apollo16/README.md) separates the effects of attitude fitting, calibration and station scoring.

## Are the film crosses driving retrieval?

Masking the cross locations after calibration changed eight station predictions across 353 photographs. The number correct stayed the same on both missions. With a common scale and the scan center, we could also evaluate the 81 scans that failed grid fitting.

The [film controls and DESPINA study](transfer/README.md) include new synthetic views away from Apollo. The Apollo terrain solver identified 9 of 24 generated views. A model that assumes the renderer's zero roll identified 16. These are separate from the image-pair Shared-Yaw benchmark.

## Full camera rotation

The [perspective experiment](perspective/README.md) fits all three rotation angles from camera rays and candidate terrain directions. It identified 166 of 216 simulated views across six regions, compared with 90 for the earlier solver. On 1,184 Apollo photographs the frozen model identified 475 stations correctly, compared with 505 for the earlier solver. The earlier solver remains the stronger overall Apollo baseline.

## Does averaging over uncertainty help?

The [uncertainty study](uncertainty/README.md) tested camera attitude, observer displacement and skyline error on 1,184 Apollo photographs. Averaging over nearby positions improved the centre-only model from 470 to 488 correct matches. The earlier joint solver still leads with 505. Confidence calibration transferred better between Apollo missions than from simulation.

## Spatial errors and occlusion

In the [simulation-calibrated study](correlated/README.md), modelling stretches of hidden skyline improved the independent-error baseline from 488 to 506 correct Apollo stations and reduced log loss. That is one more match than the earlier joint solver. The primary model, which also correlated adjacent terrain errors, reached 495 and had worse probability estimates than the independent baseline.

## Does 3D terrain covariance improve visibility matching?

The [terrain covariance study](terrain_covariance/README.md) integrates a shared error field over the 3D points forming the skyline. It identified 504 of 1,184 Apollo photographs, compared with 506 for visibility alone and 471 for independent shifts of the same size. Mean log loss fell slightly from 1.678 to 1.669 versus visibility alone. The experiment did not establish a gain in both accuracy and confidence.

## Can a different ridge become visible?

The [direct DEM rendering experiment](probabilistic_dem/README.md) perturbed the terrain before finding the highest point along each sightline. On Apollo 15–17 it recovered 496 stations, versus 506 for the nominal map and 492 with the original terrain point held fixed. The broader simulation calibration produced overconfident forecasts on the photographs.

The [dense terrain experiment](dense/README.md) used one camera pose for the skyline, internal ridges, possible crater rims and shaded terrain. It recovered 509 of 1,184 photographs versus 505 for the original skyline solver. Apollo 15 gained 13 correct matches, Apollo 16 lost seven and Apollo 17 lost two. The pooled difference was uncertain and calibration error increased.

The [joint pose and lighting study](joint/README.md) summed evidence over five poses and sixteen solar directions. It recovered 494 photographs versus 509 for one pose with the best light. Coarsening the Apollo 15 ground map from 2 to 50 m raised the joint count from 118 to 133. Twelve of the fifteen additional matches came from the Lunar Module station.

The [multiscale study](multiscale/README.md) allowed five camera positions per station and compared two terrain scales. The full model recovered 521 photographs versus 509 for the single-position dense baseline. Its Brier score improved from 0.673 to 0.649. The recall gain was uncertain across stations. A separately calibrated variant with uniform terrain weights recovered 527 photographs.

## Reproduce the tables

With Python 3.11 or later and NumPy installed, run this command from the repository root.

```sh
python reproduce.py
```

The script checks archived predictions and rebuilds the tables without a GPU or network connection. Each experiment directory describes the additional data, software and checkpoints needed to start from images. The repository includes scores, fitted camera parameters and derived terrain profiles. Original film scans and neural network weights are external.

## Reading guide

- [Shared-Yaw equations and rotation control](HorizonStudy/Method.md)
- [Apollo 15 photo-to-render comparisons](ApolloStudy/results/summary.csv)
- [Apollo 15 camera estimates](TerrainPose/results/poses.csv)
- [Apollo 17 film calibration and station results](apollo17/README.md)
- [Related work in lunar navigation and place recognition](LITERATURE.md)

The image experiments use [Galatea](https://github.com/RaunakDune/galatea-lunar-vpr) and [DESPINA](https://github.com/RaunakDune/despina-implementation-update). The DESPINA metrics implementation carries its [original license](ApolloStudy/DESPINA-LICENSE.txt).

