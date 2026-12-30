# Low Sun at the Artemis candidate regions

Near the lunar south pole the Sun stands a few degrees above the horizon. Much of the skyline can be dark, so the bright edge in a photograph is often not the skyline of the map. The matcher of this study knows the hour and works out, for every place on the map, where the highest sunlit ground should appear. It also reads the direction of the Sun from each photograph with a network trained on polar light, and it allows for a systematic error of that network. The method, networks and [plan](plan.md) were made on simulation alone and [frozen](https://github.com/RaunakDune/shared-yaw-lunarvpr/commit/712a015) before the test ground was rendered.

- **Artemis regions, simulated.** From six photographs with sparse links the matcher identified 121 of 132 new places. The matcher of the [last study](../sun_heading/README.md) identified 96. With the links of the image matches the counts are 123 for the new matcher and 105 for the soft solver.
- **Chang'e 3.** On eight real panoramas from the rover and the lander, the landing site had the highest score among eleven places in seven cases with a Sun heading and in five without. With all views and the new heading it ranked first or second among 201 places in all eight. With six views one panorama fell to rank 30.
- **Chandrayaan-3.** On 19 single photographs from the rover Pragyan the method failed. With all 19 together the landing site ranked 94th of 201, which is no better than guessing. In at least five of them the horizon is formed by relief less than 40 m away that the map does not contain.
- **Correcting the Sun heading.** Allowing for the network's error lowered the log loss on simulated mare with bent headings by 0.07 bits and changed no decision. At the pole it made no difference.

![Expected lit edge in two simulated photographs, places identified on simulation, and ranks of the real landing sites](pole.svg)

## Artemis regions

The test ground is the 5 m terrain of Nobile Rim 1 and 2, Haworth, de Gerlache Rim 2, Malapert Massif and Leibnitz Beta Plateau, which is called Mons Mouton Plateau in the current list. They are six of the nine regions that NASA has listed as candidates since 2024. The matcher sees only the older LOLA map with added error. Each of the 132 places is compared with ten others in its region. Values are correct first choices and log loss in bits.

| Method | Six views, sparse links | Six views, all links | All views, sparse links | All views, all links |
|---|---:|---:|---:|---:|
| Soft solver | | 105 (1.01) | | |
| True skyline | 92 (1.52) | 93 (1.39) | 105 (1.06) | 110 (0.94) |
| True skyline, Sun heading of the last study | 96 (1.32) | 101 (1.09) | 109 (0.96) | 115 (0.76) |
| Lit edge | 111 (1.27) | 119 (0.75) | 122 (0.36) | 124 (0.29) |
| **Lit edge, new Sun heading** | **121 (0.44)** | **123 (0.30)** | **127 (0.12)** | **130 (0.09)** |
| Lit edge, true headings | 122 (0.27) | 123 (0.26) | 128 (0.10) | 130 (0.07) |

| Primary comparison for the new matcher | Accuracy, points | Log loss, bits | Corrected / broken | Supported |
|---|---:|---:|---:|---|
| Matcher of the last study, sparse links | +18.9 (+12.1 to +25.8) | -0.88 (-1.18 to -0.60) | 26 / 1 | yes |
| Soft solver, links as found | +13.6 (+6.8 to +20.5) | -0.71 (-1.05 to -0.40) | 21 / 3 | yes |

Intervals are 95% from resampled stations. Resampled regions give the same conclusions. With sparse links and six views, 112 of the 113 answers given with more than 90% confidence were right. ([Summary](polar.csv), [paired intervals](polar_paired.csv), [decisions](polar_decisions.csv))

**Where it helps.** The gain comes from the 80 stations in sunlight, where the count rises from 46 to 70 with six views and sparse links. The 52 stations in shadow were already easy, with 50 and 51 correct. We have not examined why. They probably stand near high ridges whose outline is distinctive. With the Sun below 2 degrees the counts are 44 and 55 of 57.

**Sun heading.** At the pole the network of the last study misses the heading by a median of 17 degrees. The networks trained on polar light miss it by 2.7 degrees, and 7% of their errors exceed 30 degrees. This heading adds 10 correct answers to the lit edge alone, and none is lost. True headings give one more.

**Position.** At the true place the median position error is 20 to 27 m within a search radius of 60 m. This recognizes a place and does not give a precise position.

**Stress tests.** These were made after the test, on half of the panoramas and with unchanged settings.

| Condition, sparse links | Last study, six views | New, six views | Last study, all views | New, all views |
|---|---:|---:|---:|---:|
| As tested | 53/66 | 62/66 | 55/66 | 64/66 |
| Clock wrong by 12 hours, Sun off by 6 degrees | 50/66 | 58/66 | 55/66 | 64/66 |
| Another 1 m of map error at 15 m and at 300 m | 49/66 | 60/66 | 54/66 | 62/66 |

([Table](robust.csv))

## Bent headings

On Apollo film the network places the Sun too close to the camera axis. The matcher now treats the size of this bend as unknown. On 66 panoramas from six new mare regions, with headings bent on purpose by up to 25 degrees, it made the same 63 correct choices as the last study and lowered the log loss by 0.070 bits (0.016 to 0.127). This meets the criterion of the plan, but the practical gain is small. With unbent headings both find 62. Without any Sun heading the count is 58. ([Summary](mare.csv), [paired intervals](mare_paired.csv))

The replay of all 89 Apollo panoramas, which earlier studies had scored, gives 75 correct at 0.71 bits. The last study had 73 at 0.82 bits, and the matcher without the Sun 72 at 1.38. On the eight Apollo 12 panoramas where the Sun had not helped, it finds 4 with the Sun and 4 without. The last study's program found 5 without it. The second pass of the matcher was rewritten for this study. ([Counts](replay_summary.csv))

## Chang'e 3

Five panoramas come from the rover Yutu at four places and three from the lander. The labels give the direction of every frame, so the heading errors are known. The table gives panoramas whose site scored highest among eleven, and the ranks among 201 places within 8 km, first for the five rover panoramas and then for the three from the lander.

| Method | All views, of 8 | Ranks among 201 | Six views, sparse links, of 8 |
|---|---:|---|---:|
| No Sun | 5 | 2, 5, 8, 3, 1 and 1, 1, 1 | 3 |
| Sun heading of the last study | 7 | 1, 3, 2, 1, 1 and 1, 1, 1 | 6 |
| New Sun heading, unknown bend | 7 | 1, 2, 2, 1, 1 and 1, 1, 1 | 6 |

The matcher and network had never seen these cameras. The median heading error over 128 wide photographs is 11.6 degrees for the new network and 10.4 after the bend found by the matcher. The network of the last study has 13.6. One in five errors exceeds 30 degrees, and 10 of these 27 are in the lander's panorama with the Sun at 44 degrees. All eight panoramas show one site, so this shows that the method carries over to other cameras and gives no accuracy. ([Scores](ce3.csv), [ranks](ce3_wide.csv), [headings](ce3_headings.csv))

## Chandrayaan-3

A [public deposit](https://doi.org/10.6084/m9.figshare.24762162) holds 19 calibrated photographs from the navigation cameras of Pragyan, at 69.4 S with the Sun 12 to 19 degrees high. We found it during the test runs and [froze](plan_chandrayaan3.md) the map and scoring before any photograph was scored. They are single views from different places, so each has its own unknown position, heading and tilt.

| Method, all 19 photographs | Rank among 11 | Rank among 201 |
|---|---:|---:|
| No Sun | 5 | 79 |
| Sun heading of the last study | 9 | 113 |
| New Sun heading, unknown bend | 8 | 94 |

Later checks point to the ground near the camera.

- If the photographs had shown the skyline of the map, a few would have been enough. In a simulation with the frozen map error the site ranks first of 201, and random sets of six identify it among eleven in at least 98% of cases. This holds even with five times the map error within 200 m ([ch3check.py](ch3check.py)).
- In the photographs taken about 40 m west of the lander, the ground hides the lander's body and legs. The horizon there is closer than 40 m. The terrain model puts it at about 400 m or more in that direction.
- No place within 600 m of the landing site stands out either, so a wrong coordinate does not explain the result ([ch3grid.py](ch3grid.py), [output](ch3_checks.txt)).
- The Sun headings are probably wrong as well. In the five photographs that show the lander they put it at an azimuth of 50 to 63 degrees ([table](ch3_lander.csv)). The [published path](https://www.researchgate.net/publication/391122629_Path_tracing_of_the_Chandrayaan-3_Rover_from_OHRC_images) of the rover puts it at roughly 90 to 115. The error has the direction known from Apollo but exceeds the 30 degrees that the matcher allows.

Pragyan's cameras stand about 0.9 m above the ground, and Yutu's about 1.5 m. Low cameras see small rises nearby as the horizon. The simulated photographs of this study are taken from 1.6 m, so the Artemis result does not cover a rover this low.

## Checks

- [audit.py](audit.py) recomputed all 5,940 simulated decisions with separate code. None differed. ([Output](audit.txt), [all tables](report.txt))
- With photographs from one block and the map of the other block of the same region, where the true place is absent, the station of the same number wins 12 of 132 times, as guessing would.
- Reversing the order of the candidates changes no score.
- No test station lies within 26 km of a station used for development, calibration or training.

## Limits

- The Artemis result comes from simulation. Ground, light, film and camera motion follow our own renderer, and we have not tested it on photographs from these regions. The Sun network failed at polar light until it was trained on it, and real polar light may differ again.
- Detail below 5 m is synthetic. In places that are never lit the terrain model has no detail of its own.
- The method needs a clock. An error of 12 hours cost 4 of 62 correct answers with six views.
- The two landing sites are single places. Chang'e 3 stood on mare with the Sun 17 to 44 degrees high, so it does not test the lit edge. Neither does Chandrayaan-3, where the Sun was above the 10 degrees below which the lit edge is used.

## Next step

Model the ground that the map cannot resolve. Unmapped rises can only raise the horizon, and more so for low cameras, so the matcher should allow errors in that direction. This can be developed on simulated photographs from 0.9 m. A larger bend should be allowed at the same time. Chandrayaan-3 has now been scored and can only serve as a check. More photographs from its rover and lander are in the ISRO archive behind a registration.
