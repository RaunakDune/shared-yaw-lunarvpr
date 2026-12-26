# Measured focal length: rerun of the Apollo results and a test on unscored film

Written before any station was scored with the new focal lengths below, and before any panorama of the second part was compared with a map.

## Part 1. Rerun

**Question.** The [camera offset study](../camera_offset/README.md) found that the focal length assumed for most Apollo 15 to 17 photographs is about 6% too short. Which of the main Apollo results change when it is corrected?

**Focal length.** Every scan is 1,100 pixels wide and shows the whole width of the 70 mm film. The crosses on the film are 10 mm apart, so frames with clear crosses give the scanner's scale, one value per mission. The scale does not depend on the frame, and the record of how each frame was cropped and resized then gives its focal length for the 61.1 mm lens ([calibrate.py](calibrate.py), [values](focal.csv)). This replaces the median per film magazine used in the last study. It explains the two scales of the Apollo 14 frames, and it also corrects the scale of 19 of the 1,505 frames that were cropped wrongly and are more than 8% off. The image center of those frames is left as it was. Frames rectified from raw scans use 579.3 pixels instead of 568.9. No map, skyline or station is involved.

**What is rerun.** The unchanged code, settings and fitted weights of each study, with only the focal length replaced:

1. single photographs with the terrain solver on [Apollo 15](../TerrainPose/README.md), [16](../apollo16/README.md) and [17](../apollo17/README.md)
2. panoramas with film marks masked: skyline and attitude models, independent pivot, pose graph and robust bundle ([marginal](../marginal/README.md))
3. independent pivot, matched pose graph and robust bundle on unmasked film ([continuous](../continuous/README.md)). The first pose graph ([geograph](../geograph/README.md), 49 of 52) used its own archive of image matches and is not repeated
4. learned image features with the skyline verifier ([contrast](../contrast/README.md)) and dense learned correspondence ([dense_learning](../dense_learning/README.md))
5. twelve-view panoramas with shared position and light ([panorama](../panorama/README.md), [multiscale](../multiscale/README.md))
6. Shared-Yaw on the Apollo 15 DESPINA gallery ([ApolloStudy](../ApolloStudy/README.md)), where only the photographs change and the rendered gallery keeps its 49 degree view
7. the trajectory filter and the soft solver of the [camera offset study](../camera_offset/README.md)

Learned image descriptors are not recomputed. Their photographs keep the original crop.

**Control.** The same programs first ran with the old focal length. They repeat all 32 archived counts ([report.py](report.py)). Scores agree to 1e-5 or better except for the graph and bundle on unmasked Apollo 15 and 17, where repeated image matching moves log scores by up to .66 and no decision.

**Reading.** We report correct decisions before and after, decisions corrected and broken, and the change of log loss where a study defines probabilities, with 95% intervals from 20,000 paired resamples of stations within missions. All of it is a replay on film used many times. A 47 degree view was already known to raise Apollo 15 from 113 to 143 of 261 photographs, and the skyline score and the filter were already scored with the magazine medians. No weight, threshold or method is chosen from these results.

## Part 2. Film that no map-based study here has scored

**Film.** Every panorama of at least six frames that was taken from one standpoint, has a published station position and can be had from the archive of film scans used before ([list](panoramas.json)). This gives 29 panoramas: five from Apollo 11, seven from Apollo 12, nine from Apollo 14, five from Apollo 15 and three from Apollo 17. Rings of nineteen of them were measured in the last study without a map. The two Apollo 15 panoramas taken standing in the lunar module hatch have a camera about 7 m above the ground, and the map assumes 1.6 m. The Station F panorama of Apollo 14 is out of focus. They stay in. Left out: Apollo 12 Middle Crescent (no published position), Apollo 14 station C1 (four frames), the Apollo 14 panoramas at the lunar module (not in the scan archive) and Apollo 16 station 10' (about 80 m from two other candidates). Some of the Apollo 15 frames were used in photograph-to-photograph retrieval in ApolloStudy.

**Candidates.** Apollo 15 and 17 use the eleven and thirteen stations of the mission, that is the earlier candidates plus the stations that these panoramas add. Apollo 11, 12 and 14 worked within a kilometer or two, so each panorama is compared with its true station and ten decoys. The decoys were drawn once at random within 6 km, at least 600 m from every station and from each other ([maps.py](maps.py), [sites](sites.json)). Horizons follow the Apollo 15 recipe with the 2 m NAC terrain model and SLDEM2015. Apollo 15 station 6 lies outside the NAC model and uses SLDEM2015 alone. As a harder secondary test the nine Apollo 14 panoramas are also compared with the eleven stations of that mission.

**Methods.** The filter, the soft solver and their controls, exactly as [frozen](../camera_offset/config.json) in the camera offset study: six scoring views, masked film marks, links from the whole sweep, rotations estimated with the camera offset.

**Primary comparisons.** The filter with offset-aware links against the soft solver with the same links, and against the filter with rotation-only links, over the 29 panoramas. We report unique top-1 accuracy with ties as failures, log loss in bits and Brier score, with 95% intervals from 20,000 paired resamples of stations within missions. A comparison is supported if the interval for accuracy or log loss excludes zero in favor of the filter and the other point estimate is no worse. With 29 panoramas only a large difference can be detected, and a result without support does not show that the methods are equal. Everything else is secondary. Nothing changes after the freeze, and later analyses will be labeled post hoc.
