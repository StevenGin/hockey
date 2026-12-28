"""Buildings record events differently: some official scorers note more shots, hits, giveaways than others, year after year.
Usage: rinks.py <project> build | goalies | players
build:   each building's factor per season, from that season and the two before (never later) -> rinks.parquet, rink_players.parquet, rink_goalies.parquet
goalies: does taking the factor out of expected goals make goalie ratings predict better?
players: the same for skaters. Needs signals.py rink first (home-to-road gaps)."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import model as M, value as V
OUT = root / 'data/clean'; KINDS = ['xg', 'hits', 'blocks', 'takeaways', 'giveaways']


def factors():
    """Log factor per building and season. The home-to-road gap is noisy, so it is averaged over three seasons and pulled toward
    zero by how well gaps have repeated in the last six seasons."""
    E = pd.read_parquet(OUT / '_rink_raw.parquet').reset_index(); n = pd.concat([pd.read_parquet(OUT / f'presence_games_{y}.parquet').groupby('home').size().rename('n').reset_index().assign(season=y) for y in range(2009, 2027)]); E = E.merge(n, on=['season', 'home']); o = []
    for y in range(2009, 2027):
        now = E[E.season == y].set_index('home'); f = {}
        a = E[E.season.between(y - 5, y)]; q = a.merge(a.assign(season=a.season + 1), on=['season', 'home'], suffixes=('', '_l'))
        for k in KINDS:
            rho = q[k].corr(q[k + '_l']) if len(q) else .5; rho = np.clip(rho, 0, .95); num = den = d2 = 0
            for i, d in enumerate((1, .6, .35)):
                p = E[E.season == y - i].set_index('home').reindex(now.index); w = (d * p.n / 41).fillna(0); num = num + w * p[k].fillna(0); den = den + w; d2 = d2 + (d ** 2 * p.n / 41).fillna(0)
            f[k] = num / den * rho / (rho + (1 - rho) * d2 / den ** 2)
        o.append(pd.DataFrame(f).assign(season=y).rename_axis('home').reset_index())
    return pd.concat(o, ignore_index=True), E


def build():
    F, E = factors(); F.to_parquet(OUT / 'rinks.parquet'); P = pd.read_parquet(OUT / '_playergames.parquet', columns=['playerId', 'season', 'gi', 'h'])
    S = pd.read_parquet(OUT / '_schedule.parquet', columns=['season', 'gi', 'home', 'team']); S = S[S.home == 1][['season', 'gi', 'team']].rename(columns={'team': 'home'}).merge(F, on=['season', 'home']); P = P.merge(S, on=['season', 'gi']); g = P.groupby(['season', 'playerId'])
    R = pd.DataFrame({'k_' + k: (np.exp(-P[k]) * P.h).groupby([P.season, P.playerId]).sum() / g.h.sum() for k in KINDS}); R.reset_index().to_parquet(OUT / 'rink_players.parquet')
    s = pd.read_parquet(OUT / 'shots.parquet', columns=['season', 'game_id', 'xGoal', 'goalieIdForShot', 'shotOnEmptyNet']); s = s[(s.shotOnEmptyNet == 0) & (s.goalieIdForShot > 0)]; h = pd.concat([pd.read_parquet(OUT / f'presence_games_{y}.parquet').assign(season=y) for y in range(2009, 2027)]); h['game_id'] %= 100000
    s = s.merge(h[['season', 'game_id', 'home']], on=['season', 'game_id'], how='left').merge(F[['season', 'home', 'xg']], on=['season', 'home'], how='left'); s['a'] = s.xGoal * np.exp(-s.xg.fillna(0)); s['playerId'] = s.goalieIdForShot.astype(int); q = s.groupby(['playerId', 'season'])[['a', 'xGoal']].sum(); (q.a / q.xGoal).rename('k').reset_index().to_parquet(OUT / 'rink_goalies.parquet')
    print('size of the factors, sd in %, first and last five seasons'); print((100 * pd.DataFrame({'2009-13': F[F.season < 2014][KINDS].std(), '2022-26': F[F.season > 2021][KINDS].std()})).round(1).T.to_string())
    # If the factor is only record keeping, goals per expected goal fall one for one in buildings that record more: slope -1. If it is real play: 0
    L = E.merge(F.assign(season=F.season + 1)[['season', 'home', 'xg']], on=['season', 'home'], suffixes=('', '_f')); L = L[L.season != 2020]
    for nm, m in (('all', L.season > 0), ('2010-18', L.season < 2019), ('2019-26', L.season >= 2019)):
        x, w = L[m].xg_f, L[m].n; y = (L.goals - L.xg)[m]; x = x - np.average(x, weights=w); b = (w * x * y).sum() / (w * x * x).sum(); e = y - b * x; se = np.sqrt((w ** 2 * x ** 2 * e ** 2).sum()) / (w * x * x).sum(); print(f'goals against expected, by last season factor, {nm}: slope {b:.2f} (se {se:.2f})')


def goalies():
    import test_goalies as G
    d = pd.read_parquet(OUT / '_shots_test.parquet', columns=['season', 'game_id', 'id', 'goal', 'xGoal', 'shotOnEmptyNet', 'goalieIdForShot']); k = ['season', 'game_id', 'id']; d = d.merge(pd.read_parquet(OUT / 'shot_xg.parquet', columns=k + ['x']), on=k)
    d = d[(d.shotOnEmptyNet == 0) & (d.goalieIdForShot > 0)].copy(); d['g'] = d.goalieIdForShot.astype(int); h = pd.concat([pd.read_parquet(OUT / f'presence_games_{y}.parquet').assign(season=y) for y in range(2009, 2027)]); h['game_id'] %= 100000
    d = d.merge(h[['season', 'game_id', 'home']], on=['season', 'game_id'], how='left').merge(pd.read_parquet(OUT / 'rinks.parquet')[['season', 'home', 'xg']], on=['season', 'home'], how='left'); a = np.exp(-d.xg.fillna(0))
    d['mpr'], d['ownr'], d['one'] = d.xGoal * a, d.x * a, 1.; d = d.rename(columns={'xGoal': 'mp', 'x': 'own'}); X = ['mp', 'own', 'mpr', 'ownr', 'one']
    for x in X:
        d[x] = d[x].astype(float) * d.goal.groupby(d.season).transform('sum') / d[x].astype(float).groupby(d.season).transform('sum')
    A = []
    for T in range(2011, 2027):
        t = d[d.season == T].groupby('g')[['goal'] + X].sum(); o = {x: G.simple(d, T, x, 500, [1, .6, .35])[0] for x in X[:4]}
        o['mp+own r'] = (o['mpr'] + o['ownr']) / 2; o['mpr, 1/.8/.6'] = G.simple(d, T, 'mpr', 500, [1, .8, .6])[0]; o['mpr, 5 seasons'] = G.simple(d, T, 'mpr', 500, [1, .8, .65, .5, .4])[0]; o['mpr, last season more'] = G.simple(d, T, 'mpr', 500, [1, .3, .1])[0]; o['mp, 5 seasons'] = G.simple(d, T, 'mp', 500, [1, .8, .65, .5, .4])[0]; o['mpr, 5 seasons flat'] = G.simple(d, T, 'mpr', 500, [1] * 5)[0]; o['mpr, 8 seasons'] = G.simple(d, T, 'mpr', 500, [.85 ** i for i in range(8)])[0]; o['mpr, k 300'] = G.simple(d, T, 'mpr', 300, [1, .6, .35])[0]
        A.append(pd.DataFrame(o).add_prefix('R:').join(t, how='inner').assign(season=T).rename_axis('g').reset_index())
    A = pd.concat(A, ignore_index=True).dropna(subset=['R:mp']); names = [c for c in A if c[:2] == 'R:']
    def cor(q, n, x):
        y, w, p = (q[x] - q.goal) / q[x], q[x], q[n]; c = lambda a, b: np.average((a - np.average(a, weights=w)) * (b - np.average(b, weights=w)), weights=w); return 100 * c(p, y) / np.sqrt(c(p, p) * c(y, y))
    for lab, m in (('2011-18', A.season < 2019), ('2019-25', A.season.between(2019, 2025)), ('2026', A.season == 2026)):
        print(lab, m.sum(), '| judged on goals saved beyond expected, by which expected goals'); print(pd.DataFrame({n: {x: cor(A[m], n, x) for x in X} for n in names}).T.round(1).to_string())
    q = A[A.season >= 2019]; q = q[q.season < 2026]; rng = np.random.default_rng(0); ix = [np.flatnonzero(q.g.values == g) for g in q.g.unique()]
    for lab, a, b in (('building correction', 'R:mpr', 'R:mp'), ('five seasons and correction', 'R:mpr, 5 seasons', 'R:mp'), ('five seasons, after the correction', 'R:mpr, 5 seasons', 'R:mpr')):
        for x in ('mpr', 'ownr', 'one', 'mp'):
            s = [cor(z, a, x) - cor(z, b, x) for z in (q.iloc[np.concatenate([ix[i] for i in rng.integers(0, len(ix), len(ix))])] for _ in range(300))]; w = sum(cor(q[q.season == T], a, x) > cor(q[q.season == T], b, x) for T in range(2019, 2026)); print(f'{lab:36s} judge {x:5s}', np.percentile(s, [2.5, 50, 97.5]).round(1), 'seasons better', w, 'of 7')

L4, L5 = dict(enumerate((1, .8, .65, .5))), dict(enumerate((1, .8, .65, .5, .4))); B = ('counts', 'xg')
VARS = {'as now': ((), {}), 'counts corrected': (('counts',), {}), 'expected goals corrected': (('xg',), {}), 'both': (B, {}), 'both, four seasons': (B, dict(back=3, decay=L4)), 'both, four seasons, habits too': (B, dict(back=3, decay=L4, fdecay=L4)), 'both, five seasons': (B, dict(back=4, decay=L5)), 'four seasons only': ((), dict(back=3, decay=L4))}


def ptest(Y):
    from test_value import pieces
    D = V.load(root); J = {}; o = {}; C = {True: {}, False: {}}                 # cross-products shared between versions
    for nm, k in (('raw', ()), ('fixed', ('xg',))):
        J[nm] = V.cross({**D, '_cross': C['xg' in k], 'rink': k}, Y + 1)
    s = J['raw']; n4 = 4 * len(s['ids'])
    for nm, (k, p) in VARS.items():
        d = {**D, '_cross': C['xg' in k], 'rink': k}; b = V.vector(V.fit(d, Y, p), s['ids'])
        o[nm] = {'goals': pieces(s['N'], s['v']['goals'], s['yy']['goals'], b, n4), 'xG corrected': pieces(s['N'], J['fixed']['v']['flurry'], J['fixed']['yy']['flurry'], b, n4), 'xG as recorded': pieces(s['N'], s['v']['flurry'], s['yy']['flurry'], b, n4)}
    return Y, o


if __name__ == '__main__':
    t0 = time.time(); mode = sys.argv[2]
    if mode == 'build':
        build()
    elif mode == 'goalies':
        goalies()
    else:
        from signals import show
        with cf.ProcessPoolExecutor(8) as ex:
            R = dict(ex.map(ptest, range(2010, 2026)))
        show(R, (('to 2017', range(2010, 2017)), ('2019-25', range(2018, 2025)), ('2026', [2025])), 'as now', ('goals', 'xG corrected', 'xG as recorded'))
    print('seconds', round(time.time() - t0))
