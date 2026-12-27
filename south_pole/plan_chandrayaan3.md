# Chandrayaan-3, added after the first freeze

The [plan](plan.md) said that Chandrayaan-3 photographs would be processed with the frozen settings if they became available. During the test runs we found 19 calibrated photographs from the navigation cameras of the rover Pragyan in a [public deposit](https://doi.org/10.6084/m9.figshare.24762162) by R. Sinha. This page was written before any of them was scored and before a Sun network saw them. The polar and mare tests were still running. The Chang'e 3 scores were known.

## Photographs

They were taken from 24 August to 1 September 2023 along the first 40 m or so of the drive, near 69.4 S. The Sun stood 12 to 19 degrees high. Each covers 40 degrees (21 mm focal length, 15 micrometer pixels, [LPSC abstract 1180](https://www.hou.usra.edu/meetings/lpsc2024/pdf/1180.pdf)). They are single photographs from different places and not a panorama. The file names hold the time, from which [ch3_sun.csv](ch3_sun.csv) gives the direction of the Sun.

[ch3.py](ch3.py) places every photograph in the 512 pixel frame of the earlier studies and subtracts the gray level of the sky, which these cameras do not set to zero. We added this step after the skyline program had found few edges without it, and checked the skylines by eye. In the photographs 17 and 18 a dark slope hides part of the true skyline, and the program follows the lit ground below it. We leave this as it is.

## Map and places

The map is the 3 m [NAC terrain model](https://data.lroc.im-ldi.com/lroc/view_rdr/NAC_DTM_VIKRAMSITE1), resampled to 5 m, with the 240 m LOLA model beyond it ([ch3_ground.py](ch3_ground.py)). The listed coordinate is the lander at 69.3741 S, 32.32 E, as given by the LROC team. The rover stood up to about 45 m west of it, within the 60 m that the matcher searches. Wrong places are drawn at random at least 1 km inside the NAC model: ten within 5 km and 200 within 8 km. The camera height is taken as 0.9 m. The headings and tilts of the rover are not published, so both are unknown to the matcher and the true headings are unknown to us.

## Scores

Every photograph gets its own position, heading and tilt. The score of a place for a set of photographs is the sum of the single scores. No setting is changed. As the Sun is higher than 10 degrees, only the true skyline is used.

1. Main result: the rank of the landing site among eleven and among 201 places for all 19 photographs together, without the Sun, with the Sun heading of the last study, and with the new one.
2. The share of random sets of 1, 3, 6 and 12 photographs that rank the site first among eleven.
3. The same with all photographs at one common position.

All photographs show one site, so this can show that the method works on this camera and at this latitude, or that it does not. It cannot give an accuracy.
