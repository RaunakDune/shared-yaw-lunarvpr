# Galatea2 on photographs from Mars

How far do networks that were trained on simulated Moon photographs carry on Mars? This is a first look and not a planned test: there was no freeze, and the second comparison below was added after the first result was known.

- **Places that Curiosity came back to.** From six photographs the image networks of [Galatea2](../galatea2/README.md) found the earlier panorama in 35 of 41 returns. SALAD as published found 25. Guessing finds 9%.
- **Closeness in time is not the reason.** Against wrong places that were photographed closer in time than the right one, Galatea2 found 16 of 21 and SALAD 11.
- **The skyline part does not work.** It expects a black sky. It marked a skyline in 5 of 81 photographs, and the sky rule refused all of them.

## Returns

[pairs.py](pairs.py) reads the public traverse map of the mission, 1,400 stops up to sol 5109. A return is a stop within 25 m of one that is at least 10 sols older, if the rover was at least 25 m away in between. One return is kept for every neighborhood of 60 m. Both visits need a panorama of at least six photographs from the left navigation camera. That leaves 41 returns, 10 to 293 sols apart, with 323 panoramas and 3,868 photographs. Each return has ten wrong places at least 100 m away.

A place scores the mean over six photographs of the largest cosine with its old photographs. Heading unknown, 95% intervals from resampled returns.

| Network | One photograph | Six | All | Six, wrong places closer in time (21 returns) |
|---|---:|---:|---:|---:|
| SALAD as published | 42% | 61% (46 to 76) | 63% | 52% (33 to 71) |
| Tuned on clean simulated pairs | 51% | 76% (61 to 88) | 78% | 71% (52 to 90) |
| Galatea2 | 60% | 85% (73 to 95) | 83% | 76% (57 to 90) |

- Galatea2 is 24 points ahead of SALAD as published (7 to 41).
- It found all 24 returns within 20 m and 11 of 17 beyond ([figures](checks.txt)).
- In 32 of the 41 returns the right panorama is also the latest of the eleven. The last column removes this help. There the wrong places were photographed closer in time to the return, before or after it, and choosing the closest in time is always wrong ([closer.py](closer.py)).
- **Confidence.** Asked about a place without an old panorama, the first score of Galatea2 was almost certain to see a known one. It lost 5.0 bits with its numbers for panoramas and 13.0 with those for single photographs. The [new score](../cautious/README.md) lost 1.0 and 0.9, where saying nothing loses 1.

## Skyline

[sky.py](sky.py) ran the skyline program and the sky rule on every 48th photograph. In the negative of a photograph the bright sky becomes dark. There the program marked a skyline in 42 of 81, and the rule accepted 24. By eye the accepted lines follow the upper edge of the ground or the distant crater rim. Where haze lies in front of the rim the line jumps between rim and near ground.

## Limits

- One rover in one crater, 41 returns. Many returns lie only weeks apart and show the rover's own tracks and its deck.
- No map was used, and terrain matching was not tried.
- Positions and pointing come from the public traverse map and the raw image list of the mission. The photographs (NASA/JPL-Caltech) are not in the repository.

`pairs.py`, `closer.py` and `pictures.py` collect the data. `score.py describe` and `sky.py` run in the environment of the lunar studies, then `score.py score`, `checks.py` and `closer_score.py`.

[All figures](score.txt), [comparison in time](closer.txt), [returns](pairs.json)
