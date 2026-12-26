# Can a separate view distinguish two competing lunar stations?

The image-derived rotation check issued **13 fixes in 52 Apollo panoramas**. Eleven were correct. Both errors placed an Apollo 15 ALSEP panorama at the lunar module. Motion tracking used 17.75 images per attempt on average. Restricting the tracker to the six images used for station scoring yielded no fixes. On the two simulated south polar sets even the longer tracks failed to connect the required views.

[Study plan](plan.md) | [Correction and freeze history](correction.md) | [Methods and replay](methods.md) | [Full results](summary.csv) | [Decision ledger](predictions.csv) | [Paired comparisons](paired.csv)

## Frozen test

Five observations propose a station and a runner-up. The planner requests a sixth view predicted to distinguish them. That photograph must raise the odds of the proposed station relative to the runner-up, preserve the winner across all candidates and pass a confidence threshold. Feature matches measure relative rotations without using a station label or DEM fit. A valid visual path must link the sixth view to each usable proposal view, with at least 55 degrees of optical-axis separation.

All new learning and calibration used simulated data. Initial training diagnostics exposed an incorrect sweep sign in the repository copy of the nonpolar renderer. We preserved the original freeze, corrected the synthetic attitude reconstruction against the actual source and refitted before test scoring. Image-only test rotations were being extracted when the correction was made. The confidence threshold was calibrated on the wider pool before requiring complete rotation paths. No calibration sweep met the full visual criteria.

| Masked mission | Forced correct / attempts | Issued | Correct fixes | Wrong fixes | Mean images used |
|---|---:|---:|---:|---:|---:|
| Apollo 15 | 11/14 | 3 | 1 | 2 | 15.0 |
| Apollo 16 | 12/16 | 5 | 5 | 0 | 17.0 |
| Apollo 17 | 19/22 | 5 | 5 | 0 | 20.0 |
| Combined | 42/52 | 13 | 11 | 2 | 17.75 |

Only six frames supply station scores. Additional frames through the sixth index can supply pairwise motion estimates. Forced decisions count every panorama, including rejected predictions. The selective rule covered 25% of attempts with 15.4% error among issued fixes. This exceeds the 10% simulation calibration target. All 1,184 masked photographs come from previously studied panoramas at 31 stations. Relative rotation truth was unavailable for the photographs.

## Which part helped?

| Apollo comparison | Correct / issued | Correct if forced /52 |
|---|---:|---:|
| Two-station planner and complete visual tracks | 11/13 | 42 |
| All-station planner and complete visual tracks | 10/11 | 41 |
| Two-station planner with only six images for tracking | No fixes | 42 |
| Allow incomplete tracks | 19/23 | 42 |
| Use station-fitted headings for separation | 9/11 | 42 |
| Drop the rotation evidence and separation gate | 21/25 | 42 |

The pair-directed action gained one correct fix and one wrong fix over the all-station action. The forced total remained 42 when the rotation term was removed. The larger change came from deciding when to abstain. With all candidates scored, the two-station policy remains below the [masked bundle's 48/52](../marginal/README.md), which uses the complete panorama.

Of 52 Apollo attempts, 50 had a usable witness and sufficient earlier support for a unique proposal. Of these, 29 had complete tracks and 22 met the separation test. The odds and final station checks left 13 accepted. The [per-fix ledger](apollo_fixes.csv) shows that the two incorrect decisions already had 96.5% and 89.4% confidence before the witness. It increased the odds by only 1.11 and 1.45 times. Requiring at least a doubling of odds would have left seven correct fixes and no errors. This [post-test sensitivity analysis](sensitivity.csv) is exploratory, with too few observations to establish reliability.

## South polar terrain below one degree

Each prior study cohort has 48 stations in four blocks near 86 S. Each trajectory repeats at three Sun elevations. These are rendered ground photographs over measured LOLA terrain. They are not real Artemis surface data or independent new test locations. In the table, forced scores use the image-tracking model. The last two columns replace the motion estimates with simulated attitude readings having independent one-degree noise per Euler axis.

| Sun elevation | First set forced /48 | Second set forced /48 | First set sensor correct / issued | Second set sensor correct / issued |
|---|---:|---:|---:|---:|
| 0.15 degrees | 10 | 25 | 3/4 | 12/13 |
| 0.45 degrees | 10 | 26 | 2/2 | 10/12 |
| 0.85 degrees | 11 | 26 | 4/7 | 10/12 |
| Total | 31/144 | 77/144 | 9/13 | 32/37 |

**No visual fix passed in either set.** The two cohorts had 86 and 207 accepted pairwise rotations, with median angular errors of 0.16 and 0.09 degrees. Only one and two sweeps respectively linked the witness to even one usable proposal frame. None linked it to every required frame. The nonpolar simulation also had zero complete tracks despite 35/36 correct forced decisions. [Rotation residuals](links.csv) and [rejection stages](stages.csv).

Synthetic fine-scale texture is generated separately for each frame. Real persistent rocks and surface texture can provide much stronger correspondence. Accordingly, this test measures the current simulator, detector, angular sampling and estimator together. It cannot establish that visual rotation tracking would fail on the real south pole.

With perfect simulated attitude, the same 50 polar fixes passed and the same nine errors remained as at one degree. Even reliable attitude does not resolve ambiguous station evidence. Tighter attitude sensing alone is unlikely to solve both problems under this model.

A useful next experiment would render persistent three-dimensional texture and rocks in world coordinates. Vary the tracking cadence while keeping the six station-scoring views fixed. That would separate loss of image overlap from a lack of repeatable features. A new evidence threshold would need a separate calibration set and fresh evaluation.
