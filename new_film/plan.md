# Unused Apollo film

Written after the photographs were listed, downloaded and searched for skylines, and before any of them was compared with a map.

## Question

On 89 Apollo panoramas that earlier studies had scored, the matcher for [relief missing from the map](../hidden_ground/README.md) identified 76 from six photographs, against 63 for the older matcher and 63 for the same program without the missing relief. The film had been scored before, so this was not a fresh test. Does the gain hold on film that no study here has scored?

On simulated drives of single photographs the same matcher gained nothing over the older one (96 and 97 of 132) and five over the program without missing relief (91). The photographs of this test are single photographs. If they behave like the simulated drives, the gain over the older matcher will be small.

## Film

[wanted.py](wanted.py) lists the 2,361 surface photographs of Apollo 11, 12, 14, 15, 16 and 17 in the image libraries of the Apollo Lunar Surface Journal that are part of none of the 1,748 frames used before. The archive of Arizona State University served 2,328 of them. The other 33 are frames of Apollo 14 magazine 67.

Nearly all are documentation photographs of samples, equipment and crew, and few overlap. [sets.py](sets.py) groups them by mission, station and moonwalk.

- For Apollo 12 the station is the nearest listed place within 60 m of the camera position that Pustynski (2021) measured, where he gives one.
- Otherwise it is the stop described on the journal page that discusses the photograph, with the mission time where a page covers several stops. Photographs taken on the way or at places without a listed position are left out.
- A photograph without a page counts only if the nearest ones with a page before and after it on the same magazine were taken at the same stop.

[doc.py](doc.py) finds skylines with the program used for all film before. It drops crops of unusual size and repeats, which are photographs at most three frames apart that image matches join without a change of position and that differ by less than 15 degrees. This leaves 892 photographs in 54 sets. The 47 sets with at least three photographs are the test. Up to now nobody has looked at the photographs, their skylines or their scores.

## Candidates

For Apollo 15, 16 and 17 the candidates are all 11 to 13 listed stations of the mission. For Apollo 11, 12 and 14 they are the station and the ten decoys of the [flat site study](../flat_sites/README.md). Two stations of Apollo 12 are new, Surveyor crater at (118, -105) m and Block crater at (116, -12) m from the lunar module. Maps, camera height (1.55 m), position search (60 m), Sun angles and networks are those of the earlier studies.

## Methods

Every photograph has its own position, heading and tilt. All photographs of a set share the place.

| Name | Matcher |
|---|---|
| old | [south_pole](../south_pole/README.md) as frozen there |
| plain | hidden_ground without missing relief |
| new | hidden_ground as frozen there |

Before the new film is scored, [film.py](film.py) ran on 37 known panoramas from six photographs each, with 46 candidate lists. It repeated all published decisions of the three matchers (27, 26 and 39 correct).

## Outcome

1. **Primary.** The chance that six random photographs of a set identify its station, averaged over 200 random choices and then over the 47 sets. Sets with three to six photographs use all of them. The same choices serve all matchers. The two comparisons are new minus old and new minus plain, with 95% intervals from 10,000 resamples of the stations and a one sided test that flips the sign of whole stations.
2. The same with all photographs of a set, and with single photographs.
3. Log loss with the output factors that hidden_ground fitted on simulated drives.
4. Apollo 11, 12 and 14 apart from Apollo 15 to 17. The gain on known film came mostly from the first three.

The gain counts as confirmed if both intervals of the primary outcome lie above zero. If only one does, the text will say which. Every result is reported whatever its sign. Nothing is changed after the first score.

## Change after the freeze

The first run stopped at a photograph in which the older matcher finds no skyline within its own limits. The program now gives that matcher no evidence for such a photograph, as in the simulated tests. No score had been read. The run was repeated from the start.
