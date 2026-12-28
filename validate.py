"""Out-of-sample test: do ratings built on past seasons predict next season's team goal difference?
Compares the matchup model with the first version and simple stats. Usage: validate.py <project>"""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M
D = M.load(root / 'data/clean'); t0 = time.time()
U = D['usage'].assign(hrs=lambda d: d.icetime / 3600); T = D['teams']; ta = T[T.situation == 'all'].set_index(['season', 'team'])
act = pd.DataFrame({'gd': (ta.goalsFor - ta.goalsAgainst) / ta.games_played, 'xgd': (ta.xGoalsFor - ta.xGoalsAgainst) / ta.games_played, 'gp': ta.games_played})
rows = []
for Y in range(2011, 2027):
    G = M.rate_goalies(D, Y - 1); X = {}
    for nm, mm in (('matchup', dict(zones=True)), ('nozone', dict(zones=False)), ('first', dict(matchup=False))):
        X[nm] = M.rate(D, Y - 1, dict(spread=1.0, **mm)).raw60
    sk = M.window(D['skaters'], Y - 1); b = M.wsum(sk[sk.situation == 'all'], ['icetime', 'I_F_points', 'OnIce_F_goals', 'OnIce_A_goals', 'gameScore'])
    h = b.icetime / 3600; big = h >= 5
    X = pd.DataFrame(X).join(pd.DataFrame({'points': b.I_F_points / h, 'plusminus': (b.OnIce_F_goals - b.OnIce_A_goals) / h, 'gamescore': b.gameScore / h}).where(big))
    j = U[(U.season == Y) & (U.kind == 'skaters')].join(X, on='playerId')
    j[X.columns] = j[X.columns].fillna(X.quantile(.2))          # no history: 20th percentile under every method
    gp = act.loc[Y].gp
    s = j[X.columns].mul(j.hrs, axis=0).groupby(j.team).sum().div(gp, axis=0)
    g = U[(U.season == Y) & (U.kind == 'goalies')].join(G.gsax60, on='playerId')
    s['goalie'] = (g.gsax60.fillna(G.gsax60.quantile(.2)) * g.hrs).groupby(g.team).sum() / gp
    s['last_gd'] = act.gd.loc[Y - 1].reindex(s.index.map(lambda x: 'ARI' if x == 'UTA' and Y == 2024 else x)).values
    s['season'] = Y; rows.append(s.join(act.loc[Y]))
Z = pd.concat(rows).reset_index().dropna()
num = [c for c in Z.columns if c not in ('team', 'season', 'gp')]
Z[num] -= Z.groupby('season')[num].transform('mean')
Z['matchup_goalie'] = Z.matchup + Z.goalie; Z['first_goalie'] = Z['first'] + Z.goalie
tr, te = Z[Z.season <= 2018], Z[Z.season.between(2019, 2025)]
names = ['matchup_goalie', 'matchup', 'nozone', 'first', 'gamescore', 'points', 'plusminus', 'last_gd']
print('team-seasons', len(tr), len(te))
print(pd.DataFrame({'train gd': {n: tr[n].corr(tr.gd) for n in names}, 'TEST gd': {n: te[n].corr(te.gd) for n in names}, 'TEST xgd': {n: te[n].corr(te.xgd) for n in names}, '2026 gd': {n: Z[Z.season == 2026][n].corr(Z[Z.season == 2026].gd) for n in names}}).round(3).to_string())
print('slope of gd on matchup: train', round(np.polyfit(tr.matchup, tr.gd, 1)[0], 2), 'test', round(np.polyfit(te.matchup, te.gd, 1)[0], 2))
print(te.groupby('season').apply(lambda d: pd.Series({n: d[n].corr(d.gd) for n in names}), include_groups=False).round(2).to_string())
rng = np.random.default_rng(0); I = rng.integers(0, len(te), (3000, len(te)))
for o in ('nozone', 'first', 'points', 'gamescore', 'plusminus', 'last_gd'):
    d = [np.corrcoef(te.matchup.values[i], te.gd.values[i])[0, 1] - np.corrcoef(te[o].values[i], te.gd.values[i])[0, 1] for i in I]
    print(f'matchup minus {o}: 95% interval', np.percentile(d, [2.5, 97.5]).round(3))
print('seconds', round(time.time() - t0))
