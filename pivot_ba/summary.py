"""Mission-stratified station bootstrap for paired sweep diagnostics."""
import numpy as np

d = np.genfromtxt('apollo.csv', delimiter=',', names=True)
rng = np.random.default_rng(2027)
weights = np.zeros((20000, len(d)), dtype=int)
for m in (15, 16, 17):
    mask = d['region'] == m
    ids, index = np.unique(d['station'][mask], return_inverse=True)
    weights[:, mask] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)),
                                      size=len(weights))[:, index]
for k in ('deg', 'bias', 'mae'):
    x, y = [abs(d[model + '_' + k]) for model in ('pure', 'full')]
    assert np.isfinite(x + y).all()
    delta = y - x
    order = delta.argsort()
    cumulative = weights[:, order].cumsum(axis=1)
    n = cumulative[:, -1:]
    estimates = np.mean([delta[order][(cumulative > rank).argmax(axis=1)]
                         for rank in ((n - 1) // 2, n // 2)], axis=0)
    print(k, 'pure, pivot, paired change, station CI, improved',
          np.median(x), np.median(y), np.median(delta),
          np.percentile(estimates, [2.5, 97.5]), sum(delta < 0))
