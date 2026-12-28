"""Does the gap between model value and box-score value mean anything? Usage: test_gap.py <project> <team|repeat> [nozones]"""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M
D = M.load(root / 'data/clean'); t0 = time.time()
rng = np.random.default_rng(0)
if sys.argv[2] == 'team':
    U = D['usage'][D['usage'].kind == 'skaters']; T = D['teams']; ta = T[T.situation == 'all'].set_index(['season', 'team'])
    gd = (ta.goalsFor - ta.goalsAgainst) / ta.games_played; out = []
    for Y in range(2011, 2026):
        R = M.add_box_score_price(D, M.rate(D, Y - 1, dict(zones='nozones' not in sys.argv, spread=1.0)), Y - 1)
        R = R[R.games_played >= 20]
        for c in ('box82', 'gap82'):          # goals per hour
            R[c + 'h'] = R[c] * M.GOALS_PER_WIN / (R.toi_gp * 82 / 60)
        j = U[U.season == Y].join(R[['box82h', 'gap82h']], on='playerId')
        j['box82h'] = j.box82h.fillna(R.box82h.quantile(.2)); j['gap82h'] = j.gap82h.fillna(0)
        s = j[['box82h', 'gap82h']].mul(j.icetime / 3600, axis=0).groupby(j.team).sum().div(ta.loc[Y].games_played, axis=0)
        s['gd'] = gd.loc[Y]; s['season'] = Y; s = s.dropna()
        s[['box82h', 'gap82h', 'gd']] -= s[['box82h', 'gap82h', 'gd']].mean(); out.append(s)
    Z = pd.concat(out)
    for nm, d in (('train 2011-18', Z[Z.season <= 2018]), ('test 2019-25', Z[Z.season >= 2019])):
        X = d[['box82h', 'gap82h']].values; y = d.gd.values
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        bs = np.array([np.linalg.lstsq(X[i], y[i], rcond=None)[0] for i in rng.integers(0, len(d), (2000, len(d)))])
        tot = X.sum(1)
        print(nm, 'n', len(d), 'coef box', b[0].round(2), np.percentile(bs[:, 0], [2.5, 97.5]).round(2), '| gap', b[1].round(2), np.percentile(bs[:, 1], [2.5, 97.5]).round(2),
              '| r box', np.corrcoef(X[:, 0], y)[0, 1].round(3), 'r box+gap', np.corrcoef(tot, y)[0, 1].round(3), '| slope on total', np.polyfit(tot, y, 1)[0].round(2))
else:
    import warnings
    keep = {}
    for Y in range(2010, 2027):
        keep[Y] = M.add_box_score_price(D, M.rate(D, Y), Y)
    r = []
    for Y in range(2010, 2024):               # Y and Y+3 windows share no seasons
        j = keep[Y].join(keep[Y + 3], rsuffix='_n', how='inner'); j = j[(j.games_played > 60) & (j.games_played_n > 60)]
        for f, g in j.groupby('F'):
            r.append(dict(Y=Y, F=f, n=len(g), **{c: g[c].corr(g[c + '_n']) for c in ('war82', 'box82', 'gap82', 'off5', 'def5', 'finish', 'pp', 'pk', 'pens')}))
    r = pd.DataFrame(r); print('correlation of ratings with ratings three years later (no shared data)')
    print(r.groupby('F').mean().round(2).to_string())
    k = keep[2026]; k = k[(k.last_season == 2026) & (k.games_played >= 40)]
    c = ['name', 'team', 'position', 'games_played', 'toi_gp', 'off5_82', 'def5_82', 'finish_82', 'pp_82', 'pk_82', 'pens_82', 'war82', 'box82', 'gap82']
    for f in (True, False):
        print(k[k.F == f].nlargest(15, 'war82')[c].round(1).to_string(index=False))
    print(k[['war82', 'box82', 'gap82']].describe().round(2).to_string())
print('seconds', round(time.time() - t0))
