"""One expected-goals model for every season, using the ingredients MoneyPuck describes for theirs (moneypuck.com/about.htm):
shot location and type, the event before (what, where, how long ago, which team), recent shots, the score, skaters on
each side, and off-wing. Ice time and penalty time left are kept out: the files record them differently on goals. Season is an input, so changes in how the league records shots are absorbed.
Every shot is scored by a model that never saw its game. Shooter identity is deliberately left out.
Also discounts shots in a flurry by the chance that an earlier one already went in (MoneyPuck's flurry adjustment).
Usage: shot_model.py <project> [season ...]   (trains on every season; with seasons given, only their values are replaced)"""
import sys, time, zipfile
from pathlib import Path
import concurrent.futures as cf
import numpy as np, pandas as pd

NUM = ['season', 'arenaAdjustedShotDistance', 'shotAngleAdjusted', 'arenaAdjustedXCordABS', 'arenaAdjustedYCordAbs', 'offWing', 'timeSinceLastEvent',
       'distanceFromLastEvent', 'speedFromLastEvent', 'lastEventxCord_adjusted', 'lastEventyCord_adjusted', 'shotAnglePlusRebound',
       'shotAnglePlusReboundSpeed', 'shotRebound', 'shotRush', 'timeSinceFaceoff', 'shootingTeamAverageTimeOnIce', 'defendingTeamAverageTimeOnIce',
       'shootingTeamMinTimeOnIce', 'defendingTeamMinTimeOnIce', 'defendingTeamMaxTimeOnIce', 'shootingTeamForwardsOnIce', 'defendingTeamForwardsOnIce']
CAT = ['shotType', 'lastEventCategory']
KEY = ['game_id', 'id', 'time', 'team', 'xGoal', 'goal', 'shotOnEmptyNet', 'homeSkatersOnIce', 'awaySkatersOnIce', 'lastEventTeam', 'isPlayoffGame']
FOLDS = 4


def train(a):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    from test_shots import ALL, SLOW, clean
    root, k = a; d = clean(pd.read_parquet(root / 'data/clean/_shots_test.parquet', columns=list(dict.fromkeys(ALL + ['season', 'game_id', 'goal', 'shotOnEmptyNet']))), ALL)
    f = (d.game_id * 7 + d.season * 13) % FOLDS == k; ok = d.shotOnEmptyNet == 0
    m = H(categorical_features=[ALL.index(c) for c in CAT], random_state=0, **SLOW).fit(d.loc[~f & ok, ALL], d.goal[~f & ok])
    return d.index[f], m.predict_proba(d.loc[f, ALL])[:, 1]

if __name__ == '__main__':
    from sklearn.metrics import roc_auc_score as auc, log_loss
    root = Path(sys.argv[1]); sys.path.insert(0, str(root)); t0 = time.time(); import test_shots as TS      # inputs, and why some fields are kept out, are set there
    src = root / 'data/clean/_shots_test.parquet'; TS.read().to_parquet(src); d = pd.read_parquet(src); p = np.zeros(len(d))
    with cf.ProcessPoolExecutor(FOLDS) as ex:
        for i, v in ex.map(train, [(root, k) for k in range(FOLDS)]):
            p[i] = v
    d['x'] = np.where(d.shotOnEmptyNet == 1, d.xGoal, p)      # empty-net shots keep MoneyPuck's value
    # flurry: shots by one team, each a rebound of the last
    d = d.sort_values(['season', 'game_id', 'time', 'id'], kind='stable'); start = (d.shotRebound != 1) | (d.team != d.team.shift()) | (d.game_id != d.game_id.shift())
    q = np.log1p(-d.x.clip(0, .99)); g = start.cumsum(); d['xf'] = d.x * np.exp(q.groupby(g).cumsum() - q)
    o = d[d.shotOnEmptyNet == 0]
    print('season  ours AUC / MoneyPuck file AUC | log loss | goals / xG ours, MoneyPuck | after offensive faceoff within 5 s: goals / xG ours, MoneyPuck')
    fac = o.timeSinceFaceoff <= 5
    for Y, s in o.groupby('season'):
        z = s[fac[s.index]]
        print(Y, f'{auc(s.goal, s.x):.3f} / {auc(s.goal, s.xGoal):.3f} | {log_loss(s.goal, s.x):.4f} / {log_loss(s.goal, s.xGoal.clip(1e-6, 1 - 1e-6)):.4f} | {s.goal.sum() / s.x.sum():.2f}, {s.goal.sum() / s.xGoal.sum():.2f} | {z.goal.sum() / z.x.sum():.2f}, {z.goal.sum() / z.xGoal.sum():.2f}')
    f = root / 'data/clean/shot_xg.parquet'; new = d[['season', 'game_id', 'id', 'time', 'team', 'x', 'xf']]; only = [int(y) for y in sys.argv[2:]]
    if only and f.exists():
        old = pd.read_parquet(f); new = pd.concat([old[~old.season.isin(only)], new[new.season.isin(only)]])
    new.to_parquet(f)
    print('flurry discount', round(1 - o.xf.sum() / o.x.sum(), 3), 'seconds', round(time.time() - t0))
