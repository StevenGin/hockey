"""How much should recent games count, and what else is missing? Usage: signals.py <project> recency | team | rink | games
recency: rate players at the middle of a season, using only games before that day, then predict the rest of the season.
team:    does a team add something beyond its players (coaching, system)? Put in the same fit, judged on the next season.
rink:    do scorers in some buildings record more shots, hits, blocks, takeaways and giveaways?
games:   recent form, home ice by team, the starting goalie and finishing, added to a prediction from player ratings.
Choices are read off seasons to 2017/18; 2019-25 is the check."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import model as M, value as V
from test_value import pieces, r
OUT = root / 'data/clean'
SEAS = {'now 1/.6/.35': (1, .6, .35), '1/.3/.1': (1, .3, .1), '1/.45/.2': (1, .45, .2), '1/.8/.6': (1, .8, .6), '1/1/1': (1, 1, 1), 'this season only': (1, 0, 0), '1/.6/.35/.2': (1, .6, .35, .2), '1/.8/.65/.5': (1, .8, .65, .5)}
HALF = [90, 180, 365, 730, 1100]            # days for a game's weight to halve


def gram(R, w):
    X = R['X']; return dict(ids=R['ids'], N=(X.T @ X.multiply((R['w'] * w)[:, None]).tocsr()).toarray(), v={y: X.T @ (R['V'][y] * w) for y in ('flurry', 'goals')}, yy={y: float((R['V'][y] ** 2 / R['w'] * w).sum()) for y in ('flurry', 'goals')}, m=len(w))


def recency(T):
    D = V.load(root); sk = D['skaters']; num = [c for c in sk.columns if sk[c].dtype.kind in 'fi' and c not in ('playerId', 'season')]
    D['skaters'] = sk = sk[sk.season <= T].copy(); sk[num] = sk[num].astype(float); sk.loc[sk.season == T, num] = 0.             # only the position is used from season T
    S = pd.read_parquet(OUT / '_schedule.parquet', columns=['season', 'gi', 'date']).drop_duplicates(['season', 'gi']); R = {}; days = {}
    dT = S[S.season == T].set_index('gi').date.sort_index(); cut = dT.sort_values().iloc[len(dT) // 2]
    for y in range(max(2009, T - 3), T + 1):
        R[y] = V.rows(D, y); days[y] = (cut - S[S.season == y].set_index('gi').date.sort_index()).dt.days.values[R[y]['game']]
    late = days[T] <= 0; t = gram(R[T], late.astype(float)); n4 = 4 * len(t['ids']); o = {}
    now = {y: gram(R[y], (days[y] > 0).astype(float)) for y in R}
    def go(nm, G, dec, **p):
        D['_cross'] = {(y, 'none'): g for y, g in G.items()}; f = V.fit(D, T, dict(extra=(), back=len(dec) - 1, decay=dict(enumerate(dec)), **p)); b = V.vector(f, t['ids'])
        o[nm] = {y: pieces(t['N'][:n4 + V.NC, :n4 + V.NC], t['v'][y], t['yy'][y], b, n4) for y in ('flurry', 'goals')}
    for nm, dec in SEAS.items():
        go(nm, now, dec)
    go('seasons before only', now, (0, .6, .35))
    for h in HALF:
        G = {y: gram(R[y], (days[y] > 0) * .5 ** (days[y] / h)) for y in R}; go(f'halves every {h} days', G, (1, 1, 1, 1))
    for h in (30,):                                                     # season weights as now, with an extra push for the latest games
        G = {**now, T: gram(R[T], (days[T] > 0) * (1 + 1. * .5 ** (days[T] / h)))}; go(f'now + last games up to double, {h} days', G, (1, .6, .35))
    return T, o


def show(R, sets, base, k=('flurry', 'goals')):
    for lab, ys in sets:
        ys = [y for y in ys if y in R]; nm0 = list(R[ys[0]])
        print(lab, len(ys), 'seasons'); print(pd.DataFrame({nm: {**{y: r(sum(R[Y][nm][y] for Y in ys)) for y in k}, **{y + ' better': sum(r(R[Y][nm][y]) > r(R[Y][base][y]) for Y in ys) for y in k}} for nm in nm0}).T.round(3).to_string(), flush=True)


def team(Y):
    """Ratings to Y judged on Y+1, with and without a separate effect for each team."""
    D = V.load(root); s = V.cross(D, Y + 1); n4 = 4 * len(s['ids']); o = {}; names = sorted(set().union(*[set(pd.read_parquet(OUT / f'presence_games_{y}.parquet').home) for y in range(2009, 2027)])); assert len(names) <= V.NT, len(names)
    f0 = V.fit(D, Y); D2 = {**{k: v for k, v in D.items() if k != '_cross'}, 'team_fx': {t: i for i, t in enumerate(names)}}
    prev = D['skaters']; prev = prev[prev.situation == 'all']; a, b = (prev[prev.season == q].set_index('playerId').team for q in (Y, Y + 1)); moved = (a.reindex(s['ids']).values != b.reindex(s['ids']).values) & a.reindex(s['ids']).notna().values
    F = {'players only': f0, **{f'with teams, pull {l:.0f}': V.fit(D2, Y, dict(lam_team=l)) for l in (1000., 200., 50.)}}
    m = np.tile(moved, 4)
    for nm, f in F.items():
        v = V.vector(f, s['ids']); o[nm] = {y: pieces(s['N'], s['v'][y], s['yy'][y], v, n4) for y in ('flurry', 'goals')}
        # movers only: everyone else held at the plain model's rating
        w = V.vector(f0, s['ids']); q = np.where(m, v, 0); rest = np.where(m, 0, w); N, x = s['N'], s['v']['flurry'] - s['N'][:, :n4] @ rest
        o[nm]['movers'] = pieces(N, x, s['yy']['flurry'] - 2 * rest @ s['v']['flurry'][:n4] + rest @ N[:n4, :n4] @ rest, q, n4)
    return Y, o


def rinkrow(Y):
    z = np.load(OUT / f'presence_{Y}.npz'); g = pd.read_parquet(OUT / f'presence_games_{Y}.parquet'); n = len(g); h = np.bincount(z['game'], z['dur'], n) / 3600
    G = pd.DataFrame({'game_id': g.game_id, 'home': g.home, 'away': g.away, 'h': h, 'xg': np.bincount(z['game'], z['fh'] + z['fa'], n), 'goals': np.bincount(z['game'], z['gh'] + z['ga'], n)})
    s = pd.read_parquet(OUT / 'shots.parquet', columns=['season', 'game_id'], filters=[('season', '==', Y)]).groupby('game_id').size(); G['shots'] = (G.game_id % 100000).map(s)
    e = pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{Y + 1}.parquet', columns=['game_id', 'event_type']); c = e.groupby(['game_id', 'event_type']).size().unstack(fill_value=0)
    for a, b in (('hits', 'HIT'), ('blocks', 'BLOCKED_SHOT'), ('takeaways', 'TAKEAWAY'), ('giveaways', 'GIVEAWAY')):
        G[a] = G.game_id.map(c[b])
    return G.assign(season=Y)


THINGS = ['shots', 'xg', 'goals', 'hits', 'blocks', 'takeaways', 'giveaways']


def rink():
    with cf.ProcessPoolExecutor(6) as ex:
        G = pd.concat(ex.map(rinkrow, range(2009, 2027)))
    G = G[G.h > .3]; o = []
    for c in THINGS:
        G[c + '_r'] = G[c] / G.h
        # total recorded per hour at home against the same team's road games; the team's own style is in both
        a = G.groupby(['season', 'home'])[c + '_r'].mean(); b = G.groupby(['season', 'away'])[c + '_r'].mean(); b.index.names = ['season', 'home']; o.append(np.log(a / b).rename(c))
    E = pd.concat(o, axis=1); E = E - E.groupby(level=0).transform('mean'); E.to_parquet(OUT / '_rink_raw.parquet'); u = E.reset_index(); w = u.assign(season=u.season + 1); q = u.merge(w, on=['season', 'home'], suffixes=('', '_last'))
    q = q[q.season != 2020]                                                  # 2020-21 was played inside divisions
    print('home-to-road gap by building: size (sd, %), and correlation with the same building a year later'); print(pd.DataFrame({c: {'sd %': 100 * E[c].std(), 'r next year': q[c].corr(q[c + '_last']), 'r 2009-17': q[q.season < 2018][c].corr(q[q.season < 2018][c + '_last']), 'r 2018-26': q[q.season >= 2018][c].corr(q[q.season >= 2018][c + '_last'])} for c in THINGS}).T.round(3).to_string())
    print('does xG gap by building go with goals gap?', q.xg.corr(q.goals).round(3), '| last xG gap with goals gap', q.xg_last.corr(q.goals).round(3), '| last shots gap with goals gap', q.shots_last.corr(q.goals).round(3))
    print('latest season, %'); print((100 * E.loc[2025]).round(0).astype(int).sort_values('hits').to_string())


def gone(T):
    """One row per team and game, using only what was known before the game (who then played how long is taken as given)."""
    D = V.load(root); f = V.fit(D, T - 1); z = np.load(OUT / f'presence_{T}.npz'); g = pd.read_parquet(OUT / f'presence_games_{T}.parquet'); n = len(g); ids = np.unique(np.r_[z['ph'].ravel(), z['pa'].ravel()]); q = V.vector(f, ids).reshape(4, -1); net = q[0] - q[1]; net[ids == 0] = 0
    date = pd.read_parquet(OUT / '_schedule.parquet', columns=['season', 'gi', 'date', 'home', 'team', 'b2b', 'in6']); date = date[date.season == T]; ev = (z['nh'] == z['na']); d = z['dur'] / 3600; ph, pa = np.searchsorted(ids, z['ph']), np.searchsorted(ids, z['pa'])
    pred = (net[ph].sum(1) - net[pa].sum(1)) * d; res = ((z['fh'] - z['fa']) - pred) * ev; P = []
    for q, s in ((ph, 1), (pa, -1)):
        i, j = np.nonzero(ids[q] > 0); P.append(pd.DataFrame({'k': q[i, j], 'gi': z['game'][i], 'home': int(s == 1), 'e': (s * res)[i], 'h': (d * ev)[i]}))
    P = pd.concat(P).groupby(['k', 'gi', 'home'], as_index=False).sum(); P['date'] = P.gi.map(date.drop_duplicates('gi').set_index('gi').date); P['playerId'] = ids[P.k]
    # shooting: goals beyond expected, from earlier seasons, and lately
    s = pd.read_parquet(OUT / 'shots.parquet', columns=['season', 'game_id', 'time', 'team', 'goal', 'xGoal', 'shooterPlayerId', 'goalieIdForShot', 'shotOnEmptyNet'], filters=[('season', '>=', T - 5), ('season', '<=', T)]); s = s[(s.shotOnEmptyNet == 0) & s.shooterPlayerId.notna()]; s['x'] = s.xGoal * s.season.map(s.groupby('season').goal.sum() / s.groupby('season').xGoal.sum())
    old = s[s.season < T]; a = old.groupby('shooterPlayerId')[['goal', 'x']].sum(); fin = (a.goal - a.x) / (a.x + 45); w = np.array([1, .8, .65, .5, .4])[T - 1 - old.season.values]; b = pd.DataFrame({'g': old.goalieIdForShot.values, 'v': w * (old.x - old.goal).values, 'x': w * old.x.values}).groupby('g').sum(); gol = b.v / (b.x + 500); low = gol[b.x < 100].mean()
    cur = s[s.season == T].copy(); cur['gi'] = cur.game_id.map(pd.Series(np.arange(n), g.game_id % 100000)); cur = cur.dropna(subset=['gi']); m = cur.groupby(['gi', 'shooterPlayerId'])[['goal', 'x']].sum(); ix = pd.MultiIndex.from_arrays([P.gi.astype(float), P.playerId.astype(float)]); m = m.reindex(ix).fillna(0); P['sg'], P['sx'] = m.goal.values, m.x.values
    P = P.sort_values(['k', 'date', 'gi']); k = P.groupby('k'); past = lambda c: k[c].cumsum() - P[c]; last = lambda c, N: k[c].transform(lambda v: v.shift(1).rolling(N, min_periods=1).sum()).fillna(0)
    P['std'] = past('e') / (past('h') + 40)
    for N in (5, 10, 20):
        P[f'hot{N}'] = last('e', N) / (last('h', N) + 40)
    P['esx'] = P.h * (past('sx') + 5 * P.sx.sum() / P.h.sum()) / (past('h') + 5); P['fin'] = P.playerId.map(fin).fillna(0) * P.esx;   # shots expected from earlier games, not this one's
    P['streak'] = (last('sg', 10) - last('sx', 10)) / (last('sx', 10) + 5) * P.esx
    out = P.assign(**{c: P[c] * P.h for c in ['std', 'hot5', 'hot10', 'hot20']}).groupby(['gi', 'home'])[['std', 'hot5', 'hot10', 'hot20', 'fin', 'streak']].sum()
    G = pd.DataFrame({'xg': np.bincount(z['game'], (z['fh'] - z['fa']) * ev, n), 'goals': np.bincount(z['game'], (z['gh'] - z['ga']) * ev, n), 'p': np.bincount(z['game'], pred * ev, n), 'home': g.home, 'away': g.away, 'season': T, 'h': np.bincount(z['game'], d * ev, n)}); G.index.name = 'gi'
    for c in out:
        G[c] = (out[c].xs(1, level='home') - out[c].xs(0, level='home')).reindex(G.index).fillna(0)
    st = date.set_index(['gi', 'home']); 
    for c in ('b2b', 'in6'):
        G[c] = (st[c].xs(1, level='home') - st[c].xs(0, level='home')).reindex(G.index)
    G['date'] = st.date.xs(1, level='home').reindex(G.index); gs = cur[cur.goalieIdForShot > 0].groupby(['gi', 'team']).goalieIdForShot.agg(lambda q: q.mode()[0]).unstack(); sx = cur.groupby(['gi', 'team']).x.sum().unstack()
    gc = cur[cur.goalieIdForShot > 0].groupby(['goalieIdForShot', 'gi'])[['goal', 'x']].sum().reset_index(); gc['date'] = gc.gi.map(G.date); gc = gc.sort_values(['goalieIdForShot', 'date']); q = gc.groupby('goalieIdForShot'); L = lambda c, N: q[c].transform(lambda v: v.shift(1).rolling(N, min_periods=1).sum()).fillna(0)
    gc['f'] = (L('x', 5) - L('goal', 5)) / (L('x', 5) + 50); gc['f_all'] = (L('x', 99) - L('goal', 99)) / (L('x', 99) + 150); gf = gc.set_index(['gi', 'goalieIdForShot'])
    for nm, src in (('goalie', None), ('goalie_hot', 'f'), ('goalie_year', 'f_all')):
        v = [(gs[t].map(gol).fillna(low) if src is None else pd.Series(gf[src].reindex(pd.MultiIndex.from_arrays([gs.index, gs[t]])).values, gs.index)).reindex(G.index).fillna(0) for t in ('AWAY', 'HOME')]         # shots by the away team are faced by the home goalie
        G[nm] = 2.2 * (v[0] - v[1])
    return G.reset_index()


def games():
    with cf.ProcessPoolExecutor(8) as ex:
        G = pd.concat(ex.map(gone, range(2011, 2027)), ignore_index=True)
    G = G[(G.h > .4)].sort_values('date').reset_index(drop=True); tr = (G.season <= 2018).values
    # what each team does beyond its players: this season so far, last season, and at home against away, before each game
    for y in ('xg',):
        b = np.linalg.lstsq(np.c_[np.ones(tr.sum()), G.p[tr]], G[y][tr], rcond=None)[0]; e = G[y] - b[0] - b[1] * G.p
    L = pd.concat([pd.DataFrame({'i': G.index, 'season': G.season, 'team': G.home, 'side': 1, 'e': e}), pd.DataFrame({'i': G.index, 'season': G.season, 'team': G.away, 'side': 0, 'e': -e})]).sort_values(['i', 'side']); k = L.groupby(['team', 'season']).e
    L['team_year'] = (k.cumsum() - L.e) / (k.cumcount() + 25); L['team_last10'] = k.transform(lambda q: q.shift(1).rolling(10, min_periods=1).sum()).fillna(0) / 35
    S = L.groupby(['team', 'season', 'side']).e.mean().unstack(); hs = ((S[1] - S[0]) / 2).unstack(); hs = hs.sub(hs.mean()); S2 = L.groupby(['team', 'season']).e.mean().unstack(); r2 = lambda q: np.corrcoef(*q.stack().rename('a').to_frame().join(q.shift(1, axis=1).stack().rename('b')).dropna().values.T)[0, 1].round(3)
    print('home edge of a team beyond the usual one: correlation with the same team a year later', r2(hs), '| team result beyond its players', r2(S2))
    prev = lambda q, t, s: np.array([np.nan_to_num(np.nanmean([q.at[a, b - i] if a in q.index and b - i in q.columns else np.nan for i in (1, 2, 3)])) for a, b in zip(t, s)])
    G['home_edge'] = prev(hs, G.home, G.season) + prev(hs, G.away, G.season); one = S2.reset_index().melt('team', var_name='season').assign(season=lambda q: q.season.astype(int) + 1).set_index(['team', 'season']).value; v = lambda t: one.reindex(pd.MultiIndex.from_arrays([t, G.season])).fillna(0).values; G['team_before'] = v(G.home) - v(G.away)
    q = L.set_index(['i', 'side'])
    for c in ('team_year', 'team_last10'):
        G[c] = (q[c].xs(1, level='side') - q[c].xs(0, level='side')).reindex(G.index)
    G['mile'] = G.home.str.startswith('Colorado').astype(float); G['nofans'] = (G.season == 2020).astype(float); G['one'] = 1.; G = G.fillna(0); G.to_parquet(OUT / '_signals_games.parquet'); te = G.season.between(2019, 2025).values
    print('home edge by season, xG and goals'); print(G.groupby('season')[['xg', 'goals']].mean().round(2).T.to_string())
    b0 = ['p']; b1 = ['one', 'p', 'b2b', 'in6']; b2 = b1 + ['std']; sets = {'players only, no home ice': b0, '+ home ice': ['one', 'p'], '+ rest (base for the rest)': b1, 'players this season so far': b2, '  then last 5 games': b2 + ['hot5'], '  then last 10 games': b2 + ['hot10'], '  then last 20 games': b2 + ['hot20'], 'home edge of that team': b1 + ['home_edge'], 'altitude': b1 + ['mile'],
        'team beyond players, last season': b1 + ['team_before'], 'team beyond players, so far': b2 + ['team_year'], '  then team last 10': b2 + ['team_year', 'team_last10'], 'goalie rating': b1 + ['goalie'], '  then goalie this season': b1 + ['goalie', 'goalie_year'], '  then goalie last 5': b1 + ['goalie', 'goalie_year', 'goalie_hot'], 'finishing': b1 + ['fin'], '  then hot shooters': b1 + ['fin', 'streak'], 'all that helped': b2 + ['team_year', 'goalie', 'fin']}
    for y in ('xg', 'goals'):
        o = {}; P = {}
        for nm, c in sets.items():
            X = G[c].values; b = np.linalg.lstsq(X[tr], G[y][tr], rcond=None)[0]; P[nm] = X @ b; se = np.sqrt(np.diag(np.linalg.inv(X[tr].T @ X[tr])) * np.var(G[y][tr] - P[nm][tr])); ref = P.get(nm if nm in ('players only, no home ice', '+ home ice', '+ rest (base for the rest)') else list(sets)[[i for i, z in enumerate(sets.values()) if z == c[:-1]][0]] if c[:-1] in list(sets.values()) else '+ rest (base for the rest)')
            q = ((G[y] - ref) ** 2 - (G[y] - P[nm]) ** 2)[te]; o[nm] = {'r 2019-25': np.corrcoef(P[nm][te], G[y][te])[0, 1], 'r 2026': np.corrcoef(P[nm][G.season == 2026], G[y][G.season == 2026])[0, 1], 'last effect': b[-1], 't to 2018': b[-1] / se[-1], 'gain t 2019-25': q.mean() / (q.std() + 1e-12) * np.sqrt(len(q))}
        print(y, 'games', te.sum()); print(pd.DataFrame(o).T.round(3).to_string())


if __name__ == '__main__':
    t0 = time.time(); mode = sys.argv[2]; TU, TE = range(2010, 2018), range(2019, 2026)
    if mode == 'recency':
        with cf.ProcessPoolExecutor(8) as ex:
            R = dict(ex.map(recency, range(2011, 2026)))
        pd.to_pickle(R, root / 'output/_recency.pkl'); show(R, (('seasons to 2017', range(2011, 2018)), ('2018', [2018]), ('2019-25', TE)), 'now 1/.6/.35')
    elif mode == 'team':
        with cf.ProcessPoolExecutor(8) as ex:
            R = dict(ex.map(team, range(2010, 2025)))
        show(R, (('to 2017', range(2010, 2017)), ('2019-25', range(2018, 2025))), 'players only', ('flurry', 'goals', 'movers'))
    elif mode == 'games':
        games()
    elif mode == 'rink':
        rink()
    print('seconds', round(time.time() - t0))
