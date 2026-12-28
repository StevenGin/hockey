"""More ambitious goalie forecasts. Usage: goalie_lab.py <project>
Same question as test_goalies.py (share of expected goals saved next season), with ratings that fade day by day, skill split by
shot type and danger, rebound control, career history, rest, and models that learn how to combine all of it.
Learned models forecasting season T are trained only on seasons before T. Choices are made on 2015-18, checked on 2019-25."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root)); sys.argv = [sys.argv[0], str(root)]
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as H, ExtraTreesRegressor as ET
from sklearn.linear_model import Ridge
import aging as A
OUT = root / 'data/clean'


def shots():
    d = pd.read_parquet(OUT / '_lab.parquet', columns=['season', 'game_id', 'id', 'goal', 'xGoal', 'shotOnEmptyNet', 'shotWasOnGoal', 'att', 'dfn', 'time', 'team', 'arenaAdjustedXCordABS', 'yCordAdjusted'])
    m = pd.read_parquet(OUT / '_shots_test.parquet', columns=['season', 'game_id', 'id', 'goalieIdForShot', 'shooterPlayerId']); x = pd.read_parquet(OUT / 'shot_xg.parquet', columns=['season', 'game_id', 'id', 'x']); k = ['season', 'game_id', 'id']
    d = d.merge(m.drop_duplicates(k), on=k, how='left').merge(x.drop_duplicates(k), on=k, how='left'); d = d[(d.shotOnEmptyNet == 0) & (d.goalieIdForShot > 0)].sort_values(k); d['g'] = d.goalieIdForShot.astype(int)
    for a, b in (('mp', 'xGoal'), ('own', 'x')):
        d[a] = d[b].astype(float) * d.goal.groupby(d.season).transform('sum') / d[b].astype(float).groupby(d.season).transform('sum')
    s = pd.read_parquet(OUT / '_schedule.parquet', columns=['season', 'game_id', 'date']); s['game_id'] = s.game_id % 100000; d = d.merge(s.drop_duplicates(['season', 'game_id']), on=['season', 'game_id'], how='left')
    q = d.groupby(['season', 'game_id', 'team']); d['reb'] = ((q.time.shift(-1) - d.time) <= 3).astype(float); d.loc[d.goal == 1, 'reb'] = np.nan; d['reb'] = d.reb - d.reb.groupby([d.season, (d.own * 20).astype(int).clip(0, 8)]).transform('mean')
    return d


def table(d, T):
    """Everything known about each goalie before season T."""
    p = d[d.season < T]; age = (pd.Timestamp(T, 9, 1) - p.date).dt.days.values; f = {}
    def rate(m, x, k, half=None, col=None):
        w = np.ones(m.sum()) if half is None else .5 ** (age[m] / half); q = p[m]; sv = (q[x] - q.goal).values if col is None else np.nan_to_num(q[col].values); e = q[x].values if col is None else np.ones(m.sum())
        a = pd.DataFrame({'g': q.g.values, 'sv': w * sv, 'e': w * e}).groupby('g').sum(); return a.sv / (a.e + k)
    al = np.ones(len(p), bool); W = np.array([1, .6, .35, 0, 0])[np.clip(T - 1 - p.season.values, 0, 4)]; a = pd.DataFrame({'g': p.g.values, 'sv': W * (p.mp - p.goal).values, 'e': W * p.mp.values}).groupby('g').sum(); f['now'] = a.sv / (a.e + 500); f['n_eff'] = a.e / 100
    for h in (250, 450, 800, 1500):
        for x in ('mp', 'own'):
            f[f'fade{h}_{x}'] = rate(al, x, 500, h)
    p = p.assign(mix=(p.mp + p.own) / 2); f['fade800_mix'] = rate(al, 'mix', 500, 800); f['fade1500_mix'] = rate(al, 'mix', 500, 1500)
    ev = (p.att == p.dfn).values; far = p.own.values < .04; near = p.own.values > .12
    for nm, m, k in (('even', ev, 400), ('uneven', ~ev, 200), ('far', far, 150), ('mid', ~far & ~near, 200), ('near', near, 300), ('ongoal', (p.shotWasOnGoal == 1).values, 400)):
        f[nm] = rate(m, 'own', k, 800)
    f['reb'] = rate(al, 'own', 1500, 800, 'reb'); last = p[p.season == T - 1]; n = last.groupby('g').size(); f['load'] = (n / (n.sum() / 32)).clip(0, 1); n2 = p[p.season == T - 2].groupby('g').size(); f['load2'] = (n2 / max(n2.sum() / 32, 1)).clip(0, 1)
    f['career'] = np.log1p(p.groupby('g').mp.sum()); f['first'] = T - p.groupby('g').season.min()
    late = last[last.date > last.date.max() - pd.Timedelta(days=75)]; f['late'] = (late.mp - late.goal).groupby(late.g).sum() / (late.mp.groupby(late.g).sum() + 100)
    F = pd.DataFrame(f); F = F[F.n_eff > 0].fillna({c: 0 for c in f}); a = A.ages(F.index, T); F['age'] = (a.fillna(a.mean()) - 28) / 5; F['age2'] = F.age ** 2
    t = d[d.season == T].groupby('g')[['goal', 'mp', 'own']].sum(); prev = last.groupby('g')[['mp']].sum()
    return F.join(t, how='inner').assign(season=T).rename_axis('g').reset_index()


def score(p, D, m):
    o = []
    for x in ('mp', 'own'):
        y = ((D[x] - D.goal) / D[x])[m]; w = D[x][m]; q = p[m]; ok = np.isfinite(q); y, w, q = y[ok], w[ok], q[ok]; c = lambda a, b: np.average((a - np.average(a, weights=w)) * (b - np.average(b, weights=w)), weights=w); o.append(100 * c(q, y) / np.sqrt(c(q, q) * c(y, y)))
    return o


if __name__ == '__main__':
    t0 = time.time(); d = shots(); print('shots', len(d), 'dated', d.date.notna().mean().round(4)); D = pd.concat([table(d, T) for T in range(2011, 2027)], ignore_index=True); P = {}
    y = (((D.mp - D.goal) / D.mp + (D.own - D.goal) / D.own) / 2).values; w = D.mp.values; base = ['now', 'n_eff', 'load', 'load2', 'career', 'first', 'age', 'age2']; parts = ['even', 'uneven', 'far', 'mid', 'near', 'ongoal', 'reb', 'late']; every = [c for c in D.columns if c not in ('g', 'goal', 'mp', 'own', 'season')]
    for c in ['now'] + [c for c in every if c.startswith('fade')] + ['far', 'mid', 'near', 'even', 'uneven', 'reb']:
        P[c] = D[c].values
    P['average of now and faded'] = (D.now + D.fade800_mix + D.fade1500_mix).values / 3
    def learn(name, make, cols, std=True):
        p = np.full(len(D), np.nan)
        for T in range(2014, 2027):
            tr, te = (D.season < T).values, (D.season == T).values; X = D[cols].values; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; X = (X - mu) / sd if std else X
            p[te] = np.mean([make(s).fit(X[tr], y[tr], sample_weight=w[tr]).predict(X[te]) for s in range(1 if std else 3)], axis=0)
        P[name] = p
    for a in (3e3, 1e4, 5e4):
        learn(f'ridge, basics, {a:.0f}', lambda s: Ridge(alpha=a), base); learn(f'ridge, everything, {a:.0f}', lambda s: Ridge(alpha=a), every)
    learn('ridge, basics and skill splits, 10000', lambda s: Ridge(alpha=1e4), base + parts)
    learn('boosting, everything', lambda s: H(learning_rate=.03, max_iter=80, max_leaf_nodes=5, min_samples_leaf=40, l2_regularization=2000, max_features=.4, random_state=s), every, False)
    learn('forest, everything', lambda s: ET(300, min_samples_leaf=15, max_features=.4, n_jobs=8, random_state=s), every, False)
    P['ridge + forest + now'] = sum((P[k] - np.nanmean(P[k])) / np.nanstd(P[k]) for k in ('ridge, everything, 10000', 'forest, everything', 'now'))
    tu, te, nw = D.season.between(2015, 2018).values, D.season.between(2019, 2025).values, (D.season == 2026).values; rng = np.random.default_rng(0); L = D.season.values; gs = D.g.unique(); R = []
    ix = {g: np.flatnonzero((D.g == g).values & te) for g in gs}; gs = np.array([g for g in gs if len(ix[g])]); boots = [np.concatenate([ix[g] for g in rng.choice(gs, len(gs))]) for _ in range(300)]
    for k, p in P.items():
        a, b, c = (np.mean(score(p, D, m)) for m in (tu, te, nw)); diff = [np.mean(score(p, D, i)) - np.mean(score(P['now'], D, i)) for i in boots] if k != 'now' else [0]
        R.append([k, a, b, c, *np.percentile(diff, [2.5, 97.5]), sum(np.mean(score(p, D, L == T)) > np.mean(score(P['now'], D, L == T)) for T in range(2019, 2026))])
    print(pd.DataFrame(R, columns=['rating', 'pick 15-18', 'test 19-25', '2026', 'gain low', 'gain high', 'seasons better of 7']).set_index('rating').round(1).to_string()); print('goalie seasons', te.sum())
    # does a goalie do worse on short rest? Compared with the same goalie the rest of that season
    g = d.groupby(['season', 'g', 'game_id'], as_index=False).agg(date=('date', 'first'), sh=('goal', 'size'), goal=('goal', 'sum'), own=('own', 'sum')); g = g.sort_values(['g', 'date']); g['rest'] = g.groupby(['g', 'season']).date.diff().dt.days; g['sv'] = g.own - g.goal; s = g.groupby(['g', 'season'])
    g['adj'] = g.sv - g.own * (s.sv.transform('sum') - g.sv) / (s.own.transform('sum') - g.own + 50); g = g[g.sh >= 15]
    sc = pd.read_parquet(OUT / '_schedule.parquet', columns=['season', 'game_id', 'team', 'b2b', 'home'])
    for nm, m in (('played yesterday', g.rest == 1), ('2 days', g.rest == 2), ('3 to 5 days', g.rest.between(3, 5)), ('6 or more', g.rest >= 6)):
        q = g[m].adj; print(f'goals saved beyond usual, {nm}: {q.mean():+.3f} a game (se {q.std() / len(q) ** .5:.3f}, {len(q)} games)')
    print('seconds', round(time.time() - t0))
