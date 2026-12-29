"""Four versions (xG corrected or not, zone starts or not) judged on actual goals in the NEXT season.
Usage: compare.py <project> <stints|teams>"""
import sys, time
from pathlib import Path
import concurrent.futures as cf
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M
V = {'raw': (False, False), 'raw + zones': (False, True), 'fixed': (True, False), 'fixed + zones': (True, True)}


def stint_scores(Y):
    """Correlation pieces between predicted 5v5 scoring and goals over every stretch of season Y+1 (score, home ice removed)."""
    out = {}
    for fx in (False, True):
        D = M.load(root / 'data/clean', fx); s = D['stints'](Y + 1); n = len(s['ids']); k = 2 * n; x = slice(k, k + 8); N = s['XX']
        for nm, (f, z) in V.items():
            if f != fx:
                continue
            e = M.on_ice_matchup(D, Y, {**M.P, 'zones': z}); lo = e[e.h5 < 15][['off5', 'def5']].mean()
            q = e[['off5', 'def5']].reindex(s['ids']).fillna(lo); b = np.r_[q.off5.values, -q.def5.values]
            E = np.linalg.pinv(N[x, x], rcond=1e-8, hermitian=True); c = N[x, :k] @ b; g = s['Xg']
            out[nm] = np.array([b @ N[:k, :k] @ b - c @ E @ c, b @ g[:k] - c @ E @ g[x], s['gg'] - g[x] @ E @ g[x]])
    return Y, out


def team_rows(Y):
    r = None
    for fx in (False, True):
        D = M.load(root / 'data/clean', fx); U = D['usage']; G = M.rate_goalies(D, Y - 1)
        X = pd.DataFrame({nm: M.rate(D, Y - 1, dict(spread=1.0, zones=z)).raw60 for nm, (f, z) in V.items() if f == fx})
        j = U[(U.season == Y) & (U.kind == 'skaters')].join(X, on='playerId'); j[X.columns] = j[X.columns].fillna(X.quantile(.2))
        s = j[X.columns].mul(j.icetime / 3600, axis=0).groupby(j.team).sum()
        g = U[(U.season == Y) & (U.kind == 'goalies')].join(G.gsax60, on='playerId')
        s['goalie ' + ('fixed' if fx else 'raw')] = (g.gsax60.fillna(G.gsax60.quantile(.2)) * g.icetime / 3600).groupby(g.team).sum()
        r = s if r is None else r.join(s)
    t = D['teams']; t = t[(t.situation == 'all') & (t.season == Y)].set_index('team')
    r = r.div(t.games_played, axis=0); r['gd'] = (t.goalsFor - t.goalsAgainst) / t.games_played
    return (r - r.mean()).assign(season=Y)


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[2] == 'stints':
        with cf.ProcessPoolExecutor(3) as ex:
            R = dict(ex.map(stint_scores, range(2018, 2026)))
        f = lambda q: 100 * q[1] / np.sqrt(q[0] * q[2])
        print('Correlation x100 with goals, by predicted season'); T = pd.DataFrame({nm: {Y + 1: f(R[Y][nm]) for Y in R} for nm in V})
        T.loc['2019-25'] = {nm: f(sum(R[Y][nm] for Y in range(2018, 2025))) for nm in V}
        T.loc['2023-25 (fix applies)'] = {nm: f(sum(R[Y][nm] for Y in (2022, 2023, 2024))) for nm in V}
        T.loc['2023-26 (fix applies)'] = {nm: f(sum(R[Y][nm] for Y in (2022, 2023, 2024, 2025))) for nm in V}
        print(T.round(3).to_string())
    else:
        with cf.ProcessPoolExecutor(4) as ex:
            Z = pd.concat(ex.map(team_rows, range(2011, 2027)))
        for nm, (fx, _) in V.items():
            Z[nm + ' +G'] = Z[nm] + Z['goalie ' + ('fixed' if fx else 'raw')]
        cols = list(V) + [v + ' +G' for v in V]
        print('Correlation with team goal difference'); P = {'train 2011-18': (2011, 2018), 'TEST 2019-25': (2019, 2025), 'fix applies 2023-25': (2023, 2025), '2026 so far': (2026, 2026)}
        print(pd.DataFrame({k: {c: d[c].corr(d.gd) for c in cols} for k, (a, b) in P.items() for d in [Z[Z.season.between(a, b)]]}).round(3).to_string())
        rng = np.random.default_rng(0)
        for lab, (a, b) in (('2019-25', (2019, 2025)), ('2023-25', (2023, 2025))):
            d = Z[Z.season.between(a, b)]; I = rng.integers(0, len(d), (3000, len(d))); g = d.gd.values
            c = lambda nm: np.array([np.corrcoef(d[nm].values[i], g[i])[0, 1] for i in I]); C = {nm: c(nm) for nm in V}
            for x, y in (('fixed', 'raw'), ('fixed + zones', 'fixed'), ('fixed + zones', 'raw')):
                print(lab, x, 'minus', y, '95% interval', np.percentile(C[x] - C[y], [2.5, 97.5]).round(4))
        for nm in V:
            print(nm, 'train slope', round(np.polyfit(Z[Z.season <= 2018][nm], Z[Z.season <= 2018].gd, 1)[0], 2))
    print('seconds', round(time.time() - t0))
