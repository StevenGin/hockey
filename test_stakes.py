"""Should play in close games count more than play in blowouts? Usage: test_stakes.py <project>
Ratings from seasons to Y with different weights, judged on season Y+1: all play, and close play only (neither side above 80%)."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V
from test_value import pieces, r
K = ['none', 'decided:0.5', 'decided:0.1', 'stakes:0.5', 'stakes:1']


def one(Y):
    D = V.load(root); s = V.cross(D, Y + 1); n4 = 4 * len(s['ids']); t = V.rows(D, Y + 1)
    wp = V.win_chance(t['score'], np.where(t['start'] < 3600, 3600 - t['start'], 300)); c = np.maximum(wp, 1 - wp) < .8
    X, w = t['X'][c], t['w'][c]; N = (X.T @ X.multiply(w[:, None]).tocsr()).toarray(); o = {}
    done = np.maximum(wp, 1 - wp) > .97
    for k in K:
        b = V.vector(V.fit(D, Y, dict(stakes=k)), s['ids']); D['_cross'] = {q: v for q, v in D['_cross'].items() if q[1] == 'none'}
        o[k] = {f'all {y}': pieces(s['N'], s['v'][y], s['yy'][y], b, n4) for y in ('flurry', 'goals')}
        o[k].update({f'close {y}': pieces(N, X.T @ t['V'][y][c], float((t['V'][y][c] ** 2 / w).sum()), b, n4) for y in ('flurry', 'goals')})
    return Y, o, (w.sum() / t['w'].sum(), t['w'][done].sum() / t['w'].sum())


if __name__ == '__main__':
    t0 = time.time()
    with cf.ProcessPoolExecutor(4) as ex:
        q = list(ex.map(one, range(2010, 2026)))
    R = {a: b for a, b, _ in q}; print('share of time close, decided', np.mean([x for *_, x in q], axis=0).round(3))
    for lab, ys in (('TRAIN to 2017', range(2010, 2017)), ('TEST 2019-25', range(2018, 2025)), ('2026', [2025])):
        T = pd.DataFrame({k: {m: r(sum(R[y][k][m] for y in ys)) for m in R[2010]['none']} for k in K}).T
        if len(ys) > 1:
            T['seasons better than none (all, close)'] = [str(tuple(sum(r(R[y][k][m]) > r(R[y]['none'][m]) for y in ys) for m in ('all flurry', 'close flurry'))) for k in K]
        print(lab); print(T.round(3).to_string())
    print('seconds', round(time.time() - t0))