"""Our expected goals against MoneyPuck's on the same shots, and tries at a better model. Usage: test_shots.py <project>
Every shot is scored by a model that never saw its game (a quarter of games held out), and 'before 2026' is trained on earlier seasons only.
Versions are chosen on 2009-18 and confirmed on 2019-26. Shooter and goalie are left out on purpose: this is chance quality."""
import sys, time, zipfile
from pathlib import Path
import concurrent.futures as cf
import numpy as np, pandas as pd
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
from shot_model import NUM, CAT, KEY

T = 'TeamAverageTimeOnIceOf'
MORE = ['averageRestDifference', 'lastEventShotAngle', 'lastEventShotDistance', 'shotAngleReboundRoyalRoad', 'shooterTimeOnIce', 'shooterTimeOnIceSinceFaceoff', 'timeDifferenceSinceChange',
        'homePenalty1TimeLeft', 'awayPenalty1TimeLeft', 'yCordAdjusted', 'xCordAdjusted', 'shootingTeamMaxTimeOnIce'] + [a + T + b for a in ('shooting', 'defending') for b in ('Forwards', 'Defencemen')]
IDS = ['goalieIdForShot', 'shooterPlayerId', 'homeTeamCode', 'awayTeamCode', 'period']
DER = ['cross', 'lateral', 'towards', 'lead', 'min_left', 'prev_shot_t', 'prev_shot_same', 'pressure', 'att_pen', 'def_pen', 'back2', 'home']


def read():
    import pyarrow.csv as pc
    t = []
    for n in ('shots_2007-2025.zip', 'shots_2026.zip'):
        z = zipfile.ZipFile(root / 'data/raw' / n)
        with z.open(z.namelist()[0]) as h:
            t.append(pc.read_csv(h, convert_options=pc.ConvertOptions(include_columns=list(dict.fromkeys(NUM + CAT + KEY + MORE + IDS)))).to_pandas())
    d = pd.concat(t, ignore_index=True); d = d[(d.season >= 2009) & d.game_id.between(20000, 29999)].sort_values(['season', 'game_id', 'time', 'id'], kind='stable').reset_index(drop=True)
    home = (d.team == 'HOME').values; d['att'] = np.where(home, d.homeSkatersOnIce, d.awaySkatersOnIce); d['dfn'] = np.where(home, d.awaySkatersOnIce, d.homeSkatersOnIce)
    d['same'] = (d.lastEventTeam == d.team).astype(float)
    for c in CAT:
        d[c] = d[c].astype('category').cat.codes.astype(float)
    y, ly = d.arenaAdjustedYCordAbs * np.sign(d.yCordAdjusted), d.lastEventyCord_adjusted
    d['cross'] = ((np.sign(d.yCordAdjusted) != np.sign(ly)) & (d.same == 1) & (d.lastEventxCord_adjusted > 25)).astype(float); d['lateral'] = (y - ly).abs() / d.timeSinceLastEvent.clip(lower=.5)
    d['towards'] = (d.arenaAdjustedXCordABS - d.lastEventxCord_adjusted) / d.timeSinceLastEvent.clip(lower=.5)
    g = [d.season, d.game_id]; hg = ((d.goal == 1) & home).astype(int); ag = ((d.goal == 1) & ~home).astype(int)
    lead = (hg.groupby(g).cumsum() - hg) - (ag.groupby(g).cumsum() - ag); d['lead'] = np.where(home, lead, -lead).clip(-4, 4); d['min_left'] = np.where(d.time < 3600, (3600 - d.time) / 60, -1)
    k = d.groupby(['season', 'game_id']); d['prev_shot_t'] = d.time - k.time.shift(1); d['prev_shot_same'] = (k.team.shift(1) == d.team).astype(float); d['back2'] = d.time - k.time.shift(2)
    d['pressure'] = sum((((d.time - k.time.shift(i)) <= 30) & (k.team.shift(i) == d.team)).astype(int) for i in range(1, 6))
    d['att_pen'] = np.where(home, d.homePenalty1TimeLeft, d.awayPenalty1TimeLeft); d['def_pen'] = np.where(home, d.awayPenalty1TimeLeft, d.homePenalty1TimeLeft); d['home'] = home.astype(float)
    return d


BASE = NUM + ['att', 'dfn', 'same'] + CAT; LEAK = ['att_pen', 'def_pen']          # a power-play goal ends the penalty, so time left is 0 on goals: gives away the answer
ALL = BASE + [c for c in MORE if 'Penalty1' not in c] + [c for c in DER if c not in LEAK]
ICE = [c for c in ALL if 'TimeOnIce' in c or c in ('averageRestDifference', 'timeDifferenceSinceChange')]
ALL = [c for c in ALL if c not in ICE]          # since 2023 ice times are logged differently on goals; fatigue is handled in value.py instead
TIMES = [c for c in BASE + MORE if 'TimeOnIce' in c]          # blank (0) far more often on goals: filled with a typical value, see clean()
FAST, SLOW = dict(learning_rate=.08, max_iter=300, max_leaf_nodes=24, min_samples_leaf=300, l2_regularization=5), dict(learning_rate=.04, max_iter=700, max_leaf_nodes=31, min_samples_leaf=200, l2_regularization=20, max_features=.4)
VERS = {'blanks as is': (BASE, FAST, None), 'current': (BASE, FAST, None), 'more inputs': (ALL, FAST, None), 'more inputs, slower': (ALL, SLOW, None), 'before 2026, current': (BASE, FAST, 2026), 'before 2026, more inputs, slower': (ALL, SLOW, 2026)}


def clean(d, cols):
    if not set(cols) & set(ICE):
        return d
    blank = {k: ~(d[k] > 0) for k in ('shootingTeamAverageTimeOnIce', 'defendingTeamMaxTimeOnIce')}
    for c in cols:
        if c in TIMES:
            side = 'defendingTeamMaxTimeOnIce' if c.startswith('def') else 'shootingTeamAverageTimeOnIce'
            bad = blank[side] if 'Min' in c or c.startswith('shooterTime') else blank[side] | ~(d[c] > 0)       # 0 is real for the freshest player
            if bad.any():
                rng = np.random.default_rng(0); d.loc[bad, c] = rng.choice(d.loc[~bad, c].values, bad.sum())      # a random real value, so nothing marks the shot
    return d


def run(name):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    t0 = time.time(); cols, p, before = VERS[name]; d = pd.read_parquet(root / 'data/clean/_shots_test.parquet', columns=list(dict.fromkeys(cols + ['season', 'game_id', 'goal', 'shotOnEmptyNet'])))
    if name != 'blanks as is':
        d = clean(d, cols)
    ok = d.shotOnEmptyNet == 0; te = ((d.game_id * 7 + d.season * 13) % 4 == 0) if before is None else (d.season == before); tr = ok & ~te
    m = H(categorical_features=[cols.index(c) for c in CAT], random_state=0, **p).fit(d.loc[tr, cols], d.goal[tr]); i = d.index[te & ok]
    return name, i, m.predict_proba(d.loc[i, cols])[:, 1], time.time() - t0


if __name__ == '__main__':
    from sklearn.metrics import roc_auc_score as auc
    t0 = time.time(); f = root / 'data/clean/_shots_test.parquet'
    if not f.exists():
        read().to_parquet(f)
    d = pd.read_parquet(f, columns=['season', 'game_id', 'goal', 'xGoal', 'timeSinceFaceoff', 'shotRebound']); print('read', round(time.time() - t0), 's', len(d), 'shots', flush=True)
    with cf.ProcessPoolExecutor(6) as ex:
        P = {n: pd.Series(p, i) for n, i, p, s in ex.map(run, VERS) if not print(n, round(s), 's', flush=True)}
    pd.DataFrame(P).to_parquet(root / 'data/clean/_shots_pred.parquet'); q = pd.DataFrame(P).join(d); q['MoneyPuck'] = q.xGoal.clip(1e-5, 1 - 1e-5)
    ll = lambda s, p: -(s.goal * np.log(p) + (1 - s.goal) * np.log(1 - p)); held = q[q.current.notna()]
    lev = lambda s, p: 1 - ll(s, p).mean() / ll(s, pd.Series(s.goal.mean(), s.index)).mean()          # share of the uncertainty about goals explained
    R = []
    for lab, a, b in (('2009-18', 2009, 2018), ('2019-22', 2019, 2022), ('2023-25', 2023, 2025), ('2026', 2026, 2026)):
        s = held[held.season.between(a, b)]
        for n in ['MoneyPuck', 'blanks as is', 'current', 'more inputs', 'more inputs, slower']:
            R.append((lab, n, len(s), auc(s.goal, s[n]), 100 * lev(s, s[n]), s.goal.sum() / s[n].sum()))
    s = q[(q.season == 2026) & q['before 2026, current'].notna()]
    for n in ['MoneyPuck', 'before 2026, current', 'before 2026, more inputs, slower']:
        R.append(('all 2026', n, len(s), auc(s.goal, s[n]), 100 * lev(s, s[n]), s.goal.sum() / s[n].sum()))
    print(pd.DataFrame(R, columns=['seasons', 'model', 'shots', 'AUC', '% explained', 'goals/xG']).round(4).to_string(index=False))
    D = (ll(s, s.MoneyPuck) - ll(s, s['before 2026, more inputs, slower'])).groupby(s.game_id).sum().values; rng = np.random.default_rng(0); z = [rng.choice(D, len(D)).sum() for _ in range(2000)]
    print('all 2026, ours better by', D.sum().round(1), 'log-likelihood points, 95%', np.percentile(z, [2.5, 97.5]).round(1)); print('seconds', round(time.time() - t0))
