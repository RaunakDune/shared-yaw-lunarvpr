# Unused Apollo film

On 89 Apollo panoramas that earlier studies had scored, the matcher for [relief missing from the map](../hidden_ground/README.md) identified 76 from six photographs, against 63 for the older matcher and 63 for the same program without the missing relief. This study repeats the comparison on film that no study here had scored. **The gain was not confirmed by the rule set beforehand.** It has the same sign, but its intervals include zero.

![Share of stations identified by the three matchers on unused Apollo film, and the gain from missing relief, both with 95% intervals](new_film.svg)

Filled marks are the planned test. Open marks use only photographs that show the sky.

## Test

The image libraries of the Apollo Lunar Surface Journal hold 2,361 surface photographs of Apollo 11 to 17 that are in none of the 1,748 frames used before. Of these, 859 form 47 sets of at least three photographs taken during one stop at one of 41 listed stations. Nearly all are documentation photographs of samples, equipment and crew. Every photograph has its own position, heading and tilt, and the matcher knows none of them. A random choice among the candidates is right in 8.8% of the sets. The candidates are the 11 to 13 stations of the mission for Apollo 15 to 17, and the station with ten decoys for Apollo 11, 12 and 14. [plan.md](plan.md) was committed with the hashes of all programs and inputs before the first score.

| 47 sets | Older matcher | Without missing relief | With missing relief |
|---|---:|---:|---:|
| Six random photographs, chance of the right station | 20.5% | 21.3% | 26.9% |
| All photographs, stations identified | 9 | 11 | 16 |
| Single photographs, chance of the right station | 17.0% | 18.3% | 17.0% |
| Log loss with six photographs, bits | 4.38 | 4.27 | 3.84 |

- **Primary outcome.** With six photographs the matcher with missing relief gains 6.4 points over the older one (95% interval -3.0 to 15.7) and 5.6 over the program without missing relief (-0.3 to 12.5).
- **All photographs.** It gains 10 sets and loses 3 against the older matcher, and gains 6 and loses 1 against the program without missing relief. Both intervals begin at zero.
- **Log loss.** It is lower by 0.54 bits (0.11 to 0.98) and by 0.43 bits (0.04 to 0.87). The new matcher is wrong with less confidence.
- **Missions.** The gain comes from Apollo 11, 12 and 14, as on the known film. With all photographs it identifies 8 of 13 sets there against 3 and 3. For Apollo 15 to 17 it identifies 8 of 34 against 6 and 8.

A single photograph gains nothing from the missing relief. This agrees with the simulated drives of the last study.

## Photographs without sky

In more than half of these photographs the camera looks down and the picture contains no sky. The skyline program was made for panoramas. It marks the upper border of such a picture, and all three matchers then compare a false skyline with the map. We saw this only after the test, when we first looked at the photographs.

[sky.py](sky.py) repeats the report for photographs in which at least half of the columns have an edge more than 16 pixels below the upper border. The rule was set after the pictures had been seen, so this is not a test. It keeps 368 of 867 photographs and 35 sets.

| 35 sets with sky | Older matcher | Without missing relief | With missing relief |
|---|---:|---:|---:|
| Six random photographs, chance of the right station | 48.6% | 44.2% | 54.7% |
| All photographs, stations identified | 17 | 16 | 22 |
| Log loss with six photographs, bits | 2.45 | 2.54 | 2.07 |

The differences with six photographs are 6.0 points (-8.8 to 19.8) and 10.4 points (0.9 to 21.9).

## Limits

- 47 sets can only show a large gain. An interval of about 19 points is wide against the 15 points gained on known film.
- The sets come from the same stations as the known film, though from other photographs. The study tests new film and few new places.
- Stations of photographs without a journal page were inferred from their neighbors on the film.
- Positions of the photographs lie within 60 m of the listed station by assumption.

## Files

| File | Content |
|---|---|
| [plan.md](plan.md), [freeze.sha256](freeze.sha256) | protocol and hashes |
| [parse.py](parse.py), [wanted.py](wanted.py), [wanted.txt](wanted.txt) | list of unused photographs |
| [sets.py](sets.py), [sets.json](sets.json), [data/keep.json](data/keep.json) | station, time and Sun of every set, and the photographs kept |
| [doc.py](doc.py), [film.py](film.py) | skylines and scores |
| [report.py](report.py), [report.txt](report.txt), [new.csv](new.csv) | results of the test |
| [sky.py](sky.py), [sky.csv](sky.csv) | photographs with sky, after the test |
| [audit.py](audit.py), [audit.txt](audit.txt) | check with a second program |

The photographs are public NASA film. They come from the March to the Moon archive of Arizona State University and are not copied here.
