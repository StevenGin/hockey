"""Skater ratings as they stood during each season, for win chances. Usage: season_ratings.py <project> [season ...]
Each season is rated again at eight evenly spaced days, and for this season also as of now, always from earlier games only. This season
counts in full and earlier ones for a little more than in the published ratings, as part of a season says less than a whole one.
What usage and a player's own shots suggest comes from earlier seasons, and this season's rink corrections are left out: both are only
known for whole seasons. Updating improved win chances in six of the seven seasons from 2019-20 to 2025-26.
Writes data/clean/season_ratings_<season>.parquet."""
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V
OUT = root / 'data/clean'; NOW = 2026; POINTS = 8; GAMES = 1312; PAST = 1.5          # earlier seasons' weights are multiplied by PAST; chosen on seasons to 2018-19
before = V.features


def cuts(T, day):
    """Days to rate on. day: date of each game, in order."""
    n = GAMES if T == NOW else len(day); c = [day[int(n * (i + 1) / (POINTS + 1))] for i in range(POINTS) if int(n * (i + 1) / (POINTS + 1)) < len(day)]; return sorted({*c, *([day[-1] + np.timedelta64(1, 'D')] if T == NOW else [])})


def one(T):
    D = V.load(root); s = D['skaters']; new = s[(s.season == T) & ~s.playerId.isin(s[s.season < T].playerId)].copy(); c = [k for k in new.columns if new[k].dtype.kind in 'fi' and k not in ('playerId', 'season')]; new[c] = 0; new['season'] = T - 1          # newcomers: only their position is known
    early = {**D, 'skaters': pd.concat([s[s.season < T], new])}; V.features = lambda D_, Y, ids, decay=None: before(early, Y - 1, ids, decay); past = {(y, 'none'): V.cross(D, y) for y in range(max(2009, T - V.P['back']), T)}
    S = pd.read_parquet(OUT / '_schedule.parquet', columns=['season', 'gi', 'date']); S = S[S.season == T].drop_duplicates('gi').set_index('gi').date; days = cuts(T, np.sort(S.values)); r = V.rows({**D, 'rink': ('counts',)}, T); X, w, y = r['X'], r['w'], r['V']['flurry']; n = 4 * len(r['ids']); ix = np.r_[np.arange(n // 2), np.arange(n, X.shape[1])]; X_ = X[:, ix]
    day = S.reindex(np.arange(r['game'].max() + 1)).values[r['game']]; part = np.searchsorted(days, day, side='right'); N, v, Ne, ve = 0., 0., 0., 0.; o = []; p = {k: {i: q * (PAST if i else 1) for i, q in V.P[k].items()} for k in ('decay', 'decay_ev')}
    gram = lambda A, m: ((A[m].T @ A[m].multiply(w[m][:, None]).tocsr()).toarray(), A[m].T @ y[m])
    for i, d in enumerate(days):
        m = part == i; a, b = gram(X, m); N, v = N + a, v + b; a, b = gram(X_, m & (r['st'] <= 2)); Ne, ve = Ne + a, ve + b; z = dict(yy={'flurry': 0.}, m=1)
        D['_cross'] = {**past, (T, 'none'): dict(ids=r['ids'], N=N, v={'flurry': v}, ev=dict(ix=ix, N=Ne, v={'flurry': ve}, **z), **z)}; q = V.vector(V.fit(D, T, p), r['ids']).reshape(4, -1); o.append(pd.DataFrame({'playerId': r['ids'], 'day': d, 'ev': q[0] - q[1], 'pp': q[2], 'pk': -q[3]}))
    pd.concat(o).to_parquet(OUT / f'season_ratings_{T}.parquet'); return T, len(days)


if __name__ == '__main__':
    with cf.ProcessPoolExecutor(5) as ex:
        for q in ex.map(one, [int(y) for y in sys.argv[2:]] or range(NOW, 2009, -1)):
            print(*q, flush=True)
