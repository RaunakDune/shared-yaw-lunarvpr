# When should lunar localization abstain?

The simulation-calibrated policy missed its 10% error target on both tests. On masked Apollo it issued 31 fixes and got six wrong. In the south polar simulation it issued 23 fixes and got nine wrong. These are closed-set decisions among candidate stations in a known area.

[Protocol frozen at efcb1a0](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/efcb1a0) | [Methods and replay](methods.md) | [Model](config.json) | [Summary](summary.csv) | [Per-panorama decisions](decisions.csv) | [Acquisition paths](steps.csv)

## Selective localization

The system estimates frame reliability from visible terrain area, brightness and texture. It combines skyline and surface orientation evidence with a uniform component to reduce the influence of poor observations. Starting with the first two frames, it chooses additional views by estimated information gain and angular separation. It may stop after two valid observations, with a maximum of six frames. A fix is a station ID. Abstentions have no station output, although decisions.csv retains the internal best guess for auditing.

The model and acquisition predictor learned from 168 simulated sweeps. Separate simulation calibration selected a 0.75 posterior threshold, with four errors among 79 fixes on 120 sweeps. All new south polar scenes and Apollo images were excluded from training and calibration. The Apollo photographs have been used in prior studies. Acquisition is a replay of stored, ordered frames.

| Frozen active policy | Attempts | Issued | Correct | Wrong | Abstained | Error among fixes | Mean frames |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nonpolar simulation | 36 | 32 | 30 | 2 | 4 | 6.3% | 3.64 |
| Apollo 15 | 14 | 12 | 8 | 4 | 2 | 33.3% | 2.64 |
| Apollo 16 | 16 | 5 | 4 | 1 | 11 | 20.0% | 5.44 |
| Apollo 17 | 22 | 14 | 13 | 1 | 8 | 7.1% | 4.32 |
| Apollo combined | 52 | 31 | 25 | 6 | 21 | 19.4% | 4.21 |
| South 0.15 degrees | 48 | 6 | 4 | 2 | 42 | 33.3% | 5.71 |
| South 0.45 degrees | 48 | 7 | 4 | 3 | 41 | 42.9% | 5.69 |
| South 0.85 degrees | 48 | 10 | 6 | 4 | 38 | 40.0% | 5.54 |
| South combined | 144 | 23 | 14 | 9 | 121 | 39.1% | 5.65 |

Mean confidence among issued fixes was 89.9% on Apollo and 83.1% in the south. Observed accuracy was 80.6% and 60.9%. Mean frames include abstentions. The 144 southern sweeps are three paired lighting conditions on 48 trajectories. Each of the four blocks contains 12 candidates at about 86 degrees south. These are rendered scenes over measured LOLA terrain, with partial occultation of a finite solar disk. They do not validate an Artemis site or a flight camera.

## Does active sensing help?

| Six-frame compulsory decision | Apollo /52 | Apollo bits | South /144 | South bits |
|---|---:|---:|---:|---:|
| Visibility mixture, active | 40 | 1.382 | 38 | 3.047 |
| Visibility mixture, spaced | 40 | 1.234 | 29 | 3.243 |
| Fusion without gate, spaced | 42 | 1.098 | 28 | 3.278 |
| Skyline, spaced | 41 | 1.189 | 28 | 3.652 |

The active advantage over spacing in the south was 6.25 percentage points with a station bootstrap interval of -1.4 to +13.9 points. On Apollo the interval was -12.3 to +11.8 points. Under abstention the active policy gave five fewer correct fixes than spacing on Apollo and two more in the south. Ungated spaced fusion issued 18 correct and three wrong polar fixes, outperforming the selective active system. The controls share the same threshold. They are not matched at equal coverage. [Paired intervals](intervals.csv).

## Can a stricter threshold prevent premature fixes?

![Correct, wrong and withheld decisions by stopping rule](fixes.svg)

| Decision rule | Apollo correct / issued | South correct / issued |
|---|---:|---:|
| First crossing at 0.75 | 25/31 | 14/23 |
| First crossing at 0.90 | 19/22 | 8/8 |
| First crossing at 0.99 | 8/8 | 1/1 |
| Wait for six, then apply 0.75 | 21/25 | 12/13 |

The two stricter thresholds were specified before testing. The eight successful south polar fixes at 0.90 came from just four stations. Zero observed errors at such low coverage cannot establish reliability. In an exploratory [wait until six](wait_six.csv) replay, the polar policy avoided eight wrong fixes at the cost of two fewer correct fixes. Only one early error turned into a correct six-frame prediction. The main change was withholding decisions.

## Visibility and geography

Only 794 of 1,728 polar frames passed the skyline support threshold. Thirteen trajectories under a particular lighting condition had fewer than two usable frames across the entire 12-frame sweep. The active six-frame policy encountered 17 ties, counted as failures. [Block breakdown](support.csv).

### Paired Sun direction follow-up

The frozen design alternated lighting branches by region. To separate the geographic and illumination effects, we rendered each trajectory again with the Sun on the opposite east-west branch, keeping the same elevation. The table combines the original and follow-up trials into matched pairs. It does not enlarge the number of independent stations.

| Sun branch | Usable frames /1728 | Six-frame correct /144 | Issued | Correct fixes | Wrong fixes |
|---|---:|---:|---:|---:|---:|
| East | 1363 | 82 | 57 | 46 | 11 |
| West | 528 | 39 | 14 | 11 | 3 |

At 303 E the active six-frame score changed from 2/36 under western lighting to 28/36 under eastern lighting. At 8 E the western branch scored 22/36 against 20/36 for eastern lighting. The skyline detector requires a positive brightness transition, so usability reflects the detector as well as the terrain and lighting. A general directional preference cannot be inferred from four blocks. [Paired observations](paired_sun.csv).

The next test should estimate whether a proposed view will expose a detectable skyline under the local solar geometry. The current planner extrapolates from acquired image quality and sequence spacing. It has no direct prediction of which facing slopes are illuminated. A separate confirmation view before committing a location is worth testing against waiting for all six frames.
