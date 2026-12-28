"""Which goalie rating best predicts the next season? Usage: test_goalies.py <project> [xg file, default shot_xg.parquet]
Rating = share of expected goals a goalie saves beyond average. Built on seasons before T, judged on season T's goals.
Judged twice, with MoneyPuck's expected goals and with ours, so neither side marks its own work. Tuned on T to 2018, confirmed on 2019-25."""
import sys, time, itertools
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.sparse.linalg import spsolve
XG = sys.argv[2] if len(sys.argv) > 2 else 'shot_xg.parquet'


def shots():
    d = pd.read_parquet(root / 'data/clean/_shots_test.parquet', columns=['season', 'game_id', 'id', 'team', 'goal', 'xGoal', 'shotOnEmptyNet', 'goalieIdForShot', 'shooterPlayerId', 'homeTeamCode', 'awayTeamCode'])
    d = d.merge(pd.read_parquet(root / 'data/clean' / XG, columns=['season', 'game_id', 'id', 'x']), on=['season', 'game_id', 'id'], how='left')
    d = d[(d.shotOnEmptyNet == 0) & (d.goalieIdForShot > 0)].copy(); assert d.x.notna().mean() > .999
    d['team_d'] = np.where(d.team == 'HOME', d.awayTeamCode, d.homeTeamCode); d['g'] = d.goalieIdForShot.astype(int); d['s'] = d.shooterPlayerId.fillna(0).astype(int)
    for a, b in (('mp', 'xGoal'), ('own', 'x')):                       # both put on the scale of goals scored that season
        d[a] = d[b] * d.goal.groupby(d.season).transform('sum') / d[b].groupby(d.season).transform('sum')
    d['one'] = d.goal.groupby(d.season).transform('mean')               # every shot the same = save percentage
    h = pd.concat([pd.read_parquet(root / f'data/clean/presence_games_{y}.parquet').assign(season=y) for y in range(2009, 2027)]); h['game_id'] %= 100000; k = pd.read_parquet(root / 'data/clean/rinks.parquet')[['season', 'home', 'xg']]
    q = d[['season', 'game_id']].merge(h[['season', 'game_id', 'home']], on=['season', 'game_id'], how='left').merge(k, on=['season', 'home'], how='left').xg.fillna(0).values; d['mpr'] = d.mp * np.exp(-q); d['mpr'] *= d.goal.groupby(d.season).transform('sum') / d.mpr.groupby(d.season).transform('sum')      # corrected for the building
    return d[['season', 'g', 's', 'team_d', 'goal', 'mp', 'own', 'one', 'mpr']]


def simple(d, T, x, k, dec):
    q = d[(d.season < T) & (d.season >= T - len(dec))]; w = np.array(dec)[T - 1 - q.season.values]
    a = pd.DataFrame({'g': q.g.values, 'sv': w * (q[x] - q.goal).values, 'x': w * q[x].values}).groupby('g').sum(); return a.sv / (a.x + k), a.x


def joint(d, T, x, kg, kt, ks, dec):
    """Goalies, the teams in front of them and the shooters they faced, all at once."""
    q = d[(d.season < T) & (d.season >= T - len(dec))]; w = np.array(dec)[T - 1 - q.season.values] ; e = q[x].values; r = (q[x] - q.goal).values
    G, gi = np.unique(q.g, return_inverse=True); tm, ti = np.unique(q.team_d.values.astype(str) + q.season.values.astype(str), return_inverse=True); S, si = np.unique(q.s, return_inverse=True)
    n = len(q); a, b, c = len(G), len(tm), len(S); X = sp.csr_matrix((np.concatenate([e, e, -e]), (np.tile(np.arange(n), 3), np.r_[gi, a + ti, a + b + si])), (n, a + b + c))
    v = w / np.maximum(e, .01); N = X.T @ X.multiply(v[:, None]).tocsr(); L = np.r_[np.full(a, kg), np.full(b, kt), np.full(c, ks)]
    sol = spsolve((N + sp.diags(L)).tocsc(), X.T @ (v * r)); return pd.Series(sol[:a], G), pd.Series(N.diagonal()[:a], G)


def feats(d, T, r, x, A):
    last = d[d.season == T - 1].groupby('g').size(); load = (last / (last.sum() / 32)).clip(0, .9); f = pd.DataFrame({'r': r}); f['load'] = load.reindex(f.index).fillna(0); a = A.ages(f.index, T); f['age'] = (a.fillna(a.mean()) - 28) / 5
    return f


def score(p, t, x):
    """Correlation with what happened (weighted by shots faced), and the share of goalie differences explained."""
    p = p.reindex(t.index); y = (t[x] - t.goal) / t[x]; w = t[x]; return p, y, w


def one(a):
    T, grid = a; d = shots(); d = d[d.season.between(T - 5, T)]; import aging as A
    t = d[d.season == T].groupby('g')[['goal', 'mp', 'own', 'one']].sum(); R = {}
    R['MoneyPuck, last season, as published'] = simple(d, T, 'mp', 1e-9, [1])[0]; R['MoneyPuck, last three seasons'] = simple(d, T, 'mp', 1e-9, [1, 1, 1])[0]
    R['Save percentage, last three seasons'] = simple(d, T, 'one', 1e-9, [1, 1, 1])[0]
    R['Ours now'] = simple(d, T, 'mpr', 500, [1, .8, .65, .5, .4])[0]; R['Ours before'] = simple(d, T, 'mp', 500, [1, .6, .35])[0]; R['Ours now, our expected goals'] = simple(d, T, 'own', 500, [1, .6, .35])[0]
    for x, k, dec in grid['simple']:
        R['simple', x, k, dec] = simple(d, T, x, k, [dec ** i for i in range(5)])[0]
    for x, kg, kt, ks, dec in grid['joint']:
        R['joint', x, kg, kt, ks, dec] = joint(d, T, x, kg, kt, ks, [dec ** i for i in range(4)])[0]
    out = pd.DataFrame(R.values(), index=pd.MultiIndex.from_tuples([(k,) if isinstance(k, str) else (str(k),) for k in R]).get_level_values(0)).T.reindex(t.index)
    f = feats(d, T, out.iloc[:, 0], 'own', A); prev = d[d.season == T - 1].groupby('g').team_d.agg(lambda q: q.mode()[0]); now = d[d.season == T].groupby('g').team_d.agg(lambda q: q.mode()[0])
    return out.join(t).assign(season=T, load=f.load, age=f.age, moved=(prev.reindex(t.index) != now) & prev.reindex(t.index).notna(), known=prev.reindex(t.index).notna()).reset_index()


if __name__ == '__main__':
    t0 = time.time(); grid = {'simple': list(itertools.product(['mp', 'own'], [150, 300, 500, 900], [.5, .7, .85])), 'joint': [('own', kg, kt, ks, dec) for kg in (200, 400) for kt in (100, 400) for ks in (60,) for dec in (.7,)] + [('own', 300, 1e7, 60, .7), ('own', 300, 200, 1e7, .7)]}
    with cf.ProcessPoolExecutor(8) as ex:
        A = pd.concat(ex.map(one, [(T, grid) for T in range(2012, 2027)]), ignore_index=True)
    A.to_parquet(root / 'data/clean/_goalie_test.parquet'); names = [c for c in A.columns if c not in ('g', 'goal', 'mp', 'own', 'one', 'season', 'load', 'age', 'moved', 'known')]
    tr, te, nw = A.season <= 2018, A.season.between(2019, 2025), A.season == 2026
    def fit(m, c):                                                      # rating plus workload and age, weights from seasons to 2018 only
        X = np.c_[np.ones(len(A)), A[c].fillna(0), A.load, A.age, A.age ** 2]; y = (A.own - A.goal) / A.own; w = np.sqrt(A.own)
        b = np.linalg.lstsq((X * w.values[:, None])[m], (y * w)[m], rcond=None)[0]; return X @ b, b
    def ev(p, m, x):
        q = m & A.known; y = ((A[x] - A.goal) / A[x])[q]; w = A[x][q]; p = pd.Series(p, A.index)[q].fillna(0); c = lambda a, b: np.average((a - np.average(a, weights=w)) * (b - np.average(b, weights=w)), weights=w)
        cor = c(p, y) / np.sqrt(c(p, p) * c(y, y)); goals = np.sqrt(np.average((w * (y - p)) ** 2)); return 100 * cor, goals
    rows = []
    def add(n, p):
        rows.append([n] + [v for m in (tr, te, nw) for v in (ev(p, m, 'mp')[0], ev(p, m, 'own')[0])] + [ev(p, te, 'mp')[1], ev(p, te, 'own')[1], ev(p, te & A.moved, 'own')[0]])
    for n in names:
        add(n, A[n])
    S = pd.DataFrame(rows, columns=['rating', 'to18 mp', 'to18 own', 'test mp', 'test own', '26 mp', '26 own', 'err mp', 'err own', 'moved']).set_index('rating'); S['pick'] = S[['to18 mp', 'to18 own']].mean(axis=1)
    bs = S[S.index.str.startswith("('simple'")].pick.idxmax(); bj = S[S.index.str.startswith("('joint'")].pick.idxmax(); rows = []
    for n in ('Ours now', bs, bj):
        p, b = fit((tr & A.known).values, n); add(n + ' + workload, age', p); print(n, 'weights: base, rating, workload, age, age^2', b.round(4))
    add('nothing (all average)', np.zeros(len(A)) + 1e-9 * np.arange(len(A)))
    E = pd.DataFrame(rows, columns=list(S.reset_index().columns[:-1])).set_index('rating'); print(pd.concat([S, E]).round(2).to_string()); print('chosen', bs, bj, 'goalie seasons', int((te & A.known).sum()), 'seconds', round(time.time() - t0))
