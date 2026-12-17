# Lunar place recognition and terrain registration

## What the literature supports

The closest comparison for the Apollo experiments is **lunar skyline matching against a terrain map**. An image descriptor benchmark alone cannot establish an advance over that literature. Position from a horizon, joint pose recovery and the use of Apollo 17 imagery all have prior art. A narrower question remains worth testing. How much place information survives illumination changes when the feature bands and the horizon must agree on one rotation? The independent-rotation control in this repository addresses that question. Its small LunarSim gain did not recur on Apollo 15.

This targeted review covers public material found through December 17, 2026. I searched IEEE Aerospace proceedings and author manuscripts, the Lunar and Planetary Science Conference (LPSC) abstract archive, NASA NTRS, ION and arXiv. Search terms included lunar rover localization, skyline, horizon mask, Apollo orientation, DEM anchoring, crater matching, cross-view geolocation and visual place recognition. I screened for surface-camera inputs or methods that supply a relevant map or pose control. Some records provide only a conference abstract or bibliographic entry. Preprints and engineering reports are identified separately. This is not a systematic review or proof of priority.

## Closest geometric work

| Work | What it changes for this study |
|---|---|
| Lee and Cheung, [local surrounding horizon mask](https://doi.org/10.1109/AERO58975.2024.10521112), IEEE Aerospace 2024 | The conference record establishes prior lunar self-localization from a horizon mask. Include a mask-only baseline before attributing a gain to the new correspondence score. |
| [Monocular Horizon Navigation](https://ntrs.nasa.gov/citations/20240011910), NASA | Studies perspective-n-point solutions from lunar topography and integration into a navigation filter. Its continuous position errors and our station hit rates answer different questions. |
| Land et al., [one-dimensional lunar skyline recognition](https://ntrs.nasa.gov/citations/20250003770), AAS/AIAA 2025 | Extracts and matches one-dimensional skyline features and demonstrates the approach with Apollo 17 material. This is the most useful direct comparator. Re-run on the same queries and terrain extents, varying heading and attitude information independently. |
| [NASA lunar surface navigation survey](https://ntrs.nasa.gov/citations/20250000720), AAS 2025 | Places skyline methods among other navigation sensors and identifies the correspondence problem. Terrain coverage and camera attitude should appear as explicit experimental variables. |
| Haase et al., [Apollo 17 coordinates and maps](https://doi.org/10.1029/2018EA000408), Earth and Space Science 2019 | Provides control locations and photo-based mapping methods. Our station proxies come from these tables. The map reference itself has historical links to Apollo photography, so this is not an independently surveyed pose test. |

## IEEE Aerospace and recent alternatives

- Matthies et al., [Lunar Rover Localization Using Craters as Landmarks](https://ieeexplore.ieee.org/abstract/document/9843714), IEEE Aerospace 2022. Crater geometry offers an alternative when several candidate stations share the same distant ridge.
- Cauligi et al., [ShadowNav](https://arxiv.org/abs/2301.04630), IEEE Aerospace 2023. Nighttime localization matches observed crater edges to an orbital catalog with an illuminated camera system. A comparison must disclose the stereo and lighting assumptions.
- Dai et al., [Visual SLAM with DEM Anchoring](https://arxiv.org/abs/2603.17229), IEEE Aerospace 2026 author manuscript. Height and surface-normal constraints enter a pose graph alongside learned image correspondences. A natural extension is to insert skyline evidence as an occasional absolute observation and measure drift over traverses.
- [Optical global localization trade study](https://www.ion.org/publications/abstract.cfm?articleID=20806), ION GNSS+ 2026. Compares crater and intensity registration under varied illumination and terrain using panoramic stereo simulations. Its separation of scene, solar elevation and sensing mode is a useful benchmark design.
- Nguyen et al., [Learning Cross-view Correspondences for Geo-localization on Planetary Surfaces](https://arxiv.org/abs/2606.29821), 2026 preprint. Uses 10,438 synthetic surface panoramas with overhead tiles, including off-center matching. This suggests a scalable candidate-retrieval stage followed by explicit terrain alignment.
- [VPR-Space](https://arxiv.org/abs/2610.35642), 2026 preprint. Sixteen analog-domain retrieval sets broaden the appearance comparison. They are useful for testing descriptor robustness, but cannot measure Apollo station performance.

## LPSC findings

LPSC abstracts are particularly useful for geometry, data provenance and potential independent checks.

- [Haase et al., LPSC 2016, 1433](https://www.hou.usra.edu/meetings/lpsc2016/pdf/1433.pdf) combine LROC and Apollo surface imagery for site mapping. This precedes the station coordinate work above.
- [Le Mouélic et al., LPSC 2025, 1047](https://www.hou.usra.edu/meetings/lpsc2025/pdf/1047.pdf) reconstruct Apollo 17 Station 7 at multiple scales. This is a candidate source for assessing local geometry in a scene where a single station coordinate simplifies the actual camera positions.
- [Nefian, LPSC 2025, 1726](https://www.hou.usra.edu/meetings/lpsc2025/pdf/1726.pdf) addresses automated lunar crater detection across regions. Treat crater detection as a possible input to localization, with a separate correspondence and pose evaluation.
- [Gauld et al., LPSC 2025, 2690](https://www.hou.usra.edu/meetings/lpsc2025/pdf/2690.pdf) study post-acquisition localization of Lunar Trailblazer orbital imagery. This concerns map registration, a different observing geometry from rover retrieval.
- [Lawrence et al., LPSC 2026, 1001](https://www.hou.usra.edu/meetings/lpsc2026/pdf/1001.pdf) report CP-21 rover development and navigation hardware. It provides mission context rather than a competing Apollo retrieval score.

## Next experiments in priority order

1. Reimplement a published skyline descriptor and horizon-mask matcher on the exact Apollo 17 split. Give each solver the same film calibration, terrain, heading coverage and rejection rule. Compare paired station results.
2. Replace the closed set with a spatial lattice around the traverse. Hold out photographs from map construction where possible. Report median and tail position errors, probability of a false fix and abstention rate.
3. Evaluate local crater or rock correspondences on the confusing station pairs. Compare their incremental effect against an independent view of the horizon and an equally sized shuffled control.
4. Use Apollo 16 for a locked replication. Freeze the fiducial acceptance rule, nominal focal length, terrain resolution, ablations and panorama grouping before scoring.

These experiments would distinguish a new retrieval contribution from better scan rectification, broader map coverage or an easier candidate set.

