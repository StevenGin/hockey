"""Does finishing, rated on earlier seasons only, show up in goals the next season, on top of the rest of Value? Usage: test_finishing.py <project>"""
import sys
root0 = sys.argv[1]; sys.path.insert(0, root0); sys.argv = ['x', root0, 'x']
from pathlib import Path; import concurrent.futures as cf, numpy as np, pandas as pd
import model as M, value as V
from teams import games, penalties
root = Path(root0)
def one(T):
    D = V.load(root); f = V.fit(D, T - 1); G, U = games(T); pen = penalties(D, T - 1); fin = M.rate(D, T - 1, dict(spread=1.0)).finish
    ids = np.unique(U.playerId); r = V.vector(f, ids).reshape(4, -1) * np.array([1, -1, 1, -1])[:, None]; k = np.searchsorted(ids, U.playerId); h = U.evh + U.pph + U.pkh
    U['v'] = (r[0] + r[1])[k] * U.evh + r[2][k] * U.pph + r[3][k] * U.pkh + pen.reindex(U.playerId).fillna(0).values * h; U['f'] = fin.reindex(U.playerId).fillna(0).values * h
    P = U.groupby(['gi', 'team'])[['v', 'f']].sum().reset_index(); G = G.merge(P, on=['gi', 'team']).sort_values('gi'); hm = pd.read_parquet(root / f'data/clean/presence_games_{T}.parquet').home.values
    a = G[G.team == hm[G.gi]].set_index('gi'); b = G[G.team != hm[G.gi]].set_index('gi'); return pd.DataFrame({'T': T, 'v': a.v - b.v, 'f': a.f - b.f, 'gd': a.gd, 'xd': a.xd}).dropna()
def reg(d, y, c):
    X = np.c_[np.ones(len(d)), d[c]]; b = np.linalg.lstsq(X, d[y], rcond=None)[0]; e = d[y] - X @ b; I = np.linalg.inv(X.T @ X); return b, np.sqrt(np.diag(I @ (X.T @ (X * (e.values ** 2)[:, None])) @ I))
if __name__ == '__main__':
    with cf.ProcessPoolExecutor(5) as ex: d = pd.concat(ex.map(one, range(2012, 2027)))
    c = lambda a, b: round(np.corrcoef(a, b)[0, 1], 4)
    for lab, q in (('2012-18', d[d['T'] <= 2018]), ('2019-25', d[d['T'].between(2019, 2025)]), ('2026 so far', d[d['T'] == 2026]), ('all', d)):
        for y in ('gd', 'xd'):
            b, s = reg(q, y, ['v', 'f']); print(lab, len(q), {'gd': 'goals', 'xd': 'expected goals'}[y], f'credit per goal of value {b[1]:.2f} (se {s[1]:.2f}), of finishing {b[2]:.2f} (se {s[2]:.2f}) | match: value {c(q.v, q[y])}, value + finishing {c(q.v + q.f, q[y])}')
    t = d[d['T'].between(2019, 2025)]; print('seasons better with finishing, goals:', sum(c(q.v + q.f, q.gd) > c(q.v, q.gd) for _, q in t.groupby('T')), 'of 7')
    S = d[d['T'] < 2026]; rng = np.random.default_rng(0); z = [np.corrcoef(S.v.values[i] + S.f.values[i], S.gd.values[i])[0, 1] - np.corrcoef(S.v.values[i], S.gd.values[i])[0, 1] for i in (rng.integers(0, len(S), len(S)) for _ in range(500))]; print('gain in match with goals, 95% range', np.percentile(z, [2.5, 50, 97.5]).round(4))
