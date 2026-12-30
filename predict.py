"""Win chances for every game, and the playoff race. Usage: predict.py <project> build [season ...] | test | live
build: for every game since 2010-11, what was known beforehand: the players' ratings to date (season_ratings.py) at their recent ice time,
       the team's expected goals and goals so far, the starting goalie's rating to date, rest and home ice.
test:  fitted on seasons to 2018-19, checked on 2019-20 to 2025-26; the playoff race is replayed from the midpoint of past seasons.
live:  every remaining game and 20,000 simulated finishes of this season. Games in the next three days use the likely lineup (lineup.py)."""
import sys, time, json, pickle
from pathlib import Path
root = Path(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else ''; ONLY = [int(y) for y in sys.argv[3:]]; sys.path.insert(0, str(root)); sys.argv[2:] = ['x']
import concurrent.futures as cf
import numpy as np, pandas as pd
import model as M, value as V, lineup as L
from teams import games, penalties
OUT = root / 'data/clean'; NOW = 2026; X = ['one', 'players', 'xg', 'gd', 'goalie', 'b2b', 'in6']; NEAR = ['lineup' if x == 'players' else x for x in X]
DIV = {'Atlantic': 'BOS BUF DET FLA MTL OTT TBL TOR', 'Metropolitan': 'CAR CBJ NJD NYI NYR PHI PIT WSH', 'Central': 'CHI COL DAL MIN NSH STL UTA WPG', 'Pacific': 'ANA CGY EDM LAK SEA SJS VAN VGK'}
D_OF = {t: d for d, s in DIV.items() for t in s.split()}; D_OF['ARI'] = 'Central'; EAST = ('Atlantic', 'Metropolitan')


def schedule(T):
    s = pd.read_parquet(root / f'data/raw/box/nhl_schedule_{T + 1}.parquet'); s = s.rename(columns={'home_team_abbr': 'home', 'away_team_abbr': 'away'})
    g = pd.read_parquet(root / f'data/raw/box/goalie_box_{T + 1}.parquet'); g = g[g.starter.fillna(False).astype(bool)]; ot = set(pd.read_parquet(root / f'data/raw/box/goalie_box_{T + 1}.parquet').query("decision=='O'").game_id)
    for a in ('home', 'away'):
        s['g_' + a] = s.game_id.map(g[g.home_away == a].drop_duplicates('game_id').set_index('game_id').player_id)
    s['ot'] = s.game_id.isin(ot); s['date'] = pd.to_datetime(s.game_date); s['done'] = s.game_state == 'OFF'; s['season'] = T
    return s[['season', 'game_id', 'game_type', 'date', 'game_time', 'home', 'away', 'home_score', 'away_score', 'done', 'ot', 'g_home', 'g_away', 'playoff_round']].sort_values(['date', 'game_id']).reset_index(drop=True)


def goalies(D, T, day):
    """Goalie ratings during a season: earlier seasons as in model.py, plus every shot so far. Returns a function of goalie and date."""
    z = D['goalies']; z = M.window(z[(z.situation == 'all') & (z.season < T)], T - 1, M.G_DECAY); k = D['g_rink'].reindex(pd.MultiIndex.from_frame(z[['playerId', 'season']])).fillna(1).values if D.get('g_rink') is not None else 1.; z = z.assign(xg=z.xGoals * k); s = z.groupby('season')[['goals', 'xg']].sum(); z['xg'] *= z.season.map(s.goals / s.xg); z = M.wsum(z, ['icetime', 'goals', 'xg']); lg = z.xg.sum() / z.icetime.sum() * 3600; b = M.rate_goalies(D, T - 1); low = b.gsax60[b.hrs < 40].mean(); add = M.P['k_goalie']; old = .8          # earlier seasons are a year further back
    s = pd.read_parquet(OUT / 'shots.parquet', columns=['game_id', 'xGoal', 'goal', 'goalieIdForShot', 'shotOnEmptyNet'], filters=[('season', '==', T)]); s = s[(s.shotOnEmptyNet == 0) & (s.goalieIdForShot > 0)]; s['date'] = (T * 1000000 + s.game_id % 1000000).map(day); s = s[s.date.notna()]
    all_ = s.groupby('date')[['goal', 'xGoal']].sum().cumsum(); C = {int(g): q.groupby('date')[['goal', 'xGoal']].sum().cumsum() for g, q in s.groupby('goalieIdForShot')}
    def at(g, d):
        x = goals = 0.; c = C.get(int(g)); c = c[c.index < d] if c is not None else []; known = g in z.index and z.xg[g] > 0
        if len(c): u = all_[all_.index < d].iloc[-1]; x, goals = c.xGoal.iloc[-1] * u.goal / u.xGoal, c.goal.iloc[-1]
        if known: x += old * z.xg[g]; goals += old * z.goals[g]
        return (x - goals + (0. if known and z.icetime[g] > 40 * 3600 else low * add / lg)) / (x + add) * lg          # newcomers start from what little-used goalies did
    return at


def one(T):
    """Regular-season team-games with features known beforehand, plus each team's latest state for games not yet played."""
    D = V.load(root); f = V.fit(D, T - 1); G, U = games(T); pen = penalties(D, T - 1); fin = M.finishing(D, T - 1); S = schedule(T); S = S[S.game_type == 'R']; ids = np.unique(U.playerId); r = V.vector(f, ids).reshape(4, -1) * np.array([1, -1, 1, -1])[:, None]; k = np.searchsorted(ids, U.playerId)
    rate = pd.DataFrame({'ev': r[0] + r[1], 'pp': r[2], 'pk': r[3], 'any': pen.reindex(ids).fillna(0).values + fin.reindex(ids).fillna(0).values, 'F': D['skaters'].drop_duplicates('playerId', keep='last').set_index('playerId').F.reindex(ids).fillna(True).values.astype(bool)}, index=ids)
    pg = pd.read_parquet(OUT / f'presence_games_{T}.parquet').set_index('game_id'); ab = pd.concat([S.set_index(['game_id', pd.Index([a] * len(S))])[a] for a in ('home', 'away')]); day = S.set_index('game_id').date; sr = pd.read_parquet(OUT / f'season_ratings_{T}.parquet'); points = np.sort(sr.day.unique()); R = [rate] + [rate.assign(**{c: q.set_index('playerId')[c].reindex(ids).fillna(rate[c]) for c in ('ev', 'pp', 'pk')}) for _, q in sr.groupby('day')]; W = L.Season(U, rate, games(T - 1)[1].groupby('playerId')[L.SIT].mean()); RW = [W.table(r_) for r_ in R]; at = lambda d: int(np.searchsorted(points, np.datetime64(d), side='right')); Q = U.assign(game_id=pg.index.values[U.gi]); Q = Q[Q.game_id.isin(day.index)]; Q['date'] = Q.game_id.map(day); dressed = {}
    for (d, i, t), q in Q.groupby(['date', 'game_id', 'team']):
        a = 'home' if t == pg.home[i] else 'away'; W.rate = RW[at(d)]; dressed[i, a] = W.worth(q.playerId.values); W.play(ab[i, a], d, q.playerId.values, q[L.SIT].values)
    goalie = goalies(D, T, day); W.rate = RW[-1]
    if T == NOW: W.goalies = {int(g): goalie(g, pd.Timestamp.max) for g in pd.unique(S[['g_home', 'g_away']].values.ravel()) if g == g}; pickle.dump(W, open(OUT / '_lineup_now.pkl', 'wb'))
    v = []
    for q in R:                                             # what each lineup was worth, by the ratings of each day
        q = q.reindex(U.playerId); x = pd.Series(q.ev.values * U.evh.values + q.pp.values * U.pph.values + q['pk'].values * U.pkh.values + q['any'].values * U[L.SIT].sum(axis=1).values, U.index).groupby([U.team, U.gi]).sum(); v.append(x - x.mean())
    P = pd.concat(v, axis=1, keys=[f'v{i}' for i in range(len(v))]).reset_index(); G = G.merge(P, on=['team', 'gi']); h = S.set_index('game_id'); G = G[G.game_id.isin(h.index)]; nm = pd.concat([S[['game_id', 'home']].rename(columns={'home': 'ab'}).assign(side='home'), S[['game_id', 'away']].rename(columns={'away': 'ab'}).assign(side='away')])
    G['side'] = np.where(G.team == G.game_id.map(pg.home), 'home', 'away'); G = nm.merge(G[['game_id', 'side', 'xd', 'gd', *[f'v{i}' for i in range(len(v))]]], on=['game_id', 'side'], how='left')
    G['lineup'] = [dressed.get(k, np.nan) for k in zip(G.game_id, G.side)]; G['date'] = G.game_id.map(h.date); G = G.sort_values(['ab', 'date', 'game_id']).reset_index(drop=True); q = G.groupby('ab')
    recent = np.column_stack([q[f'v{i}'].transform(lambda s: s.ffill().shift(1).rolling(10, min_periods=1).mean()).fillna(q[f'v{i}'].transform('first')) for i in range(len(v))]); G['players'] = recent[np.arange(len(G)), np.searchsorted(points, G.date.values.astype(points.dtype), side='right')]; played = q.xd.transform(lambda s: s.notna().cumsum().shift(1)).fillna(0)
    for a, b in (('xg', 'xd'), ('gd', 'gd')):
        G[a + '_'] = q[b].transform(lambda s: s.fillna(0).cumsum().shift(1)).fillna(0) / (played + (15 if a == 'xg' else 25))
    G['xg'] = G.pop('xg_'); G['gd'] = G.pop('gd_'); rest = q.date.diff().dt.days; G['b2b'] = (rest == 1).astype(float); G['in6'] = sum(((G.date - q.date.shift(i)).dt.days <= 6).astype(float) for i in range(1, 5))
    s = S.set_index('game_id'); G['g'] = np.where(G.side == 'home', G.game_id.map(s.g_home), G.game_id.map(s.g_away)); G['goalie'] = [goalie(g, d) if g == g else np.nan for g, d in zip(G.g, G.date)]
    return G[['game_id', 'side', 'ab', 'date', 'players', 'xg', 'gd', 'b2b', 'in6', 'goalie', 'g', 'lineup']].assign(season=T)


def table(G=None):
    G = pd.read_parquet(OUT / '_pregame.parquet') if G is None else G; S = pd.concat([schedule(T) for T in sorted(G.season.unique())]); c = ['players', 'xg', 'gd', 'goalie', 'b2b', 'in6', 'lineup']; H, A = (G[G.side == s].set_index('game_id')[c] for s in ('home', 'away'))
    d = (H - A.reindex(H.index)).reset_index(); d = S[S.game_type == 'R'].merge(d, on='game_id'); d['one'] = 1.; d['win'] = (d.home_score > d.away_score).astype(float); d['total'] = d.home_score + d.away_score; return d


def fit(d, cols, pull=3.):
    """Logistic regression, lightly pulled toward zero."""
    Z = d[cols].fillna(0).values; y = d.win.values; b = np.zeros(len(cols)); L = np.diag([0. if c == 'one' else pull for c in cols])
    for _ in range(12):
        p = 1 / (1 + np.exp(-Z @ b)); b += np.linalg.solve(Z.T @ (Z * (p * (1 - p))[:, None]) + L, Z.T @ (y - p) - L @ b)
    return b


prob = lambda d, cols, b: 1 / (1 + np.exp(-d[cols].fillna(0).values @ b))
SERIES = np.array([1, 1, 0, 0, 1, 0, 1])


def simulate(teams, pts, rw, wins, gm, strength, b0, otp, sd, n=20000, seed=0, need=True):
    """gm: remaining games (home index, away index, logit). Returns chances per team. Team strength itself is uncertain (sd, in logits)."""
    rng = np.random.default_rng(seed); k = len(teams); e = rng.normal(0, sd, (n, k)); P, R, W = (np.tile(np.asarray(q, float), (n, 1)) for q in (pts, rw, wins)); row = np.arange(n)
    for h, a, z in gm:
        p = 1 / (1 + np.exp(-(z + e[:, h] - e[:, a]))); w = rng.random(n) < p; ot = rng.random(n) < otp
        for t, won in ((h, w), (a, ~w)):
            P[:, t] += 2. * won + (~won & ot); R[:, t] += won & ~ot; W[:, t] += won
    key = P * 1e6 + R * 1e3 + W + rng.random((n, k)) * .5; div = np.array([D_OF[t] for t in teams]); out = {'points': P.mean(0), 'p10': np.percentile(P, 10, axis=0), 'p90': np.percentile(P, 90, axis=0)}; rank = lambda ix: ix[np.argsort(-key[:, ix], axis=1)]
    base = lambda x, y, home: 1 / (1 + np.exp(-(strength[x] - strength[y] + e[row, x] - e[row, y] + b0 * (2 * home - 1))))
    def series(x, y):                                       # best of seven; the team with the better record starts at home
        s = key[row, x] < key[row, y]; x, y = np.where(s, y, x), np.where(s, x, y); u = rng.random((n, 7)); w = np.stack([u[:, i] < base(x, y, SERIES[i]) for i in range(7)], 1); return np.where(w.sum(1) >= 4, x, y)
    made = np.zeros((n, k), bool); first = np.zeros((n, k), bool); stages = []; conf = []
    for ds in (EAST, ('Central', 'Pacific')):
        o = {d: rank(np.flatnonzero(div == d)) for d in ds}; top = {d: o[d][:, :3] for d in ds}; rest = np.concatenate([o[d][:, 3:] for d in ds], 1); q = np.take_along_axis(rest, np.argsort(-np.take_along_axis(key, rest, 1), axis=1), 1)[:, :2]
        for d in ds:
            np.put_along_axis(made, top[d], True, 1); first[row, top[d][:, 0]] = True
        np.put_along_axis(made, q, True, 1); a, c = top[ds[0]], top[ds[1]]; best = key[row, a[:, 0]] > key[row, c[:, 0]]
        r1 = [(a[:, 0], np.where(best, q[:, 1], q[:, 0])), (a[:, 1], a[:, 2]), (c[:, 0], np.where(best, q[:, 0], q[:, 1])), (c[:, 1], c[:, 2])]; w1 = [series(*m) for m in r1]; w2 = [series(w1[0], w1[1]), series(w1[2], w1[3])]; w3 = series(*w2); stages.append((w1, w2, [w3])); conf.append(w3)
    cup = series(*conf); c = lambda ws: sum(np.bincount(w, minlength=k) for w in ws) / n
    out.update(playoffs=made.mean(0), division=first.mean(0), round2=c(stages[0][0] + stages[1][0]), conf_final=c(stages[0][1] + stages[1][1]), final=c(conf), cup=c([cup])); return pd.DataFrame(out, index=teams)


def standings(d):
    o = {}
    for r in d.itertuples():
        for t, w in ((r.home, r.win == 1), (r.away, r.win == 0)):
            q = o.setdefault(t, [0, 0, 0, 0, 0]); q[0] += 1; q[1] += 2 * w + (not w and r.ot); q[2] += w and not r.ot; q[3] += w; q[4] += (not w and r.ot)
    return pd.DataFrame(o, index=['gp', 'pts', 'rw', 'w', 'otl']).T


def state(G, d, cut, b, cols):
    """Each team's strength in logits as of a date, without home ice, rest or who is in goal."""
    q = G[G.date <= cut].sort_values('date').groupby('ab').last(); c = [x for x in cols if x in ('players', 'xg', 'gd')]; w = dict(zip(cols, b)); return sum(w[x] * q[x] for x in c)


def usual(G, cut, out=(), now=None):
    """Expected goalie rating for a team: recent starts decide who plays, apart from those out hurt."""
    q = G[(G.date <= cut) & G.goalie.notna()].sort_values('date').groupby('ab').tail(20); q = q if now is None else q.assign(goalie=q.g.map(now).fillna(q.goalie)); return q[~q.g.isin(out)].groupby('ab').goalie.mean().reindex(q.ab.unique()).fillna(q.groupby('ab').goalie.mean())


def race(T, d, G, b, sd, frac=.5, n=4000):
    D_OF['PHX'] = 'Pacific'; D_OF['ARI'] = 'Pacific' if T < 2021 else 'Central'          # Arizona changed division
    s = d[d.season == T].sort_values('date'); cut = s.date.iloc[int(len(s) * frac)]; g = G[G.season == T]; past, fut = s[s.date <= cut], s[s.date > cut]; st = standings(past); teams = sorted(st.index); ix = {t: i for i, t in enumerate(teams)}; w = dict(zip(X, b))
    z = (state(g, s, cut, b, X) + w['goalie'] * usual(g, cut)).reindex(teams).values; gm = [(ix[r.home], ix[r.away], b[0] + z[ix[r.home]] - z[ix[r.away]] + w['b2b'] * (r.b2b or 0) + w['in6'] * (r.in6 or 0)) for r in fut.itertuples()]
    st = st.loc[teams]; o = simulate(teams, st.pts, st.rw, st.w, gm, z, b[0], past.ot.mean(), sd, n); P = schedule(T); P = P[P.game_type == 'P']; o['made'] = o.index.isin(set(P.home) | set(P.away)).astype(int)
    f = standings(s).loc[teams]; o['final_pts'] = f.pts; o['pace'] = st.pts / st.gp * f.gp; lead = pd.Series([D_OF[t] in EAST for t in teams], teams); o['now_in'] = (st.pts / st.gp).groupby(lead).rank(ascending=False) <= 8; o['season'] = T; return o


def playoff_games(d, G, b):
    """Every playoff game since 2011, with team strengths as they stood when the regular season ended."""
    o = []
    for T in range(2010, NOW):
        g = G[G.season == T]; s = d[d.season == T]; cut = s[s.done].date.max(); z = state(g, s, cut, b, X) + dict(zip(X, b))['goalie'] * usual(g, cut); P = schedule(T); P = P[(P.game_type == 'P') & P.done]; o.append(pd.DataFrame({'season': T, 'one': 1., 'edge': (P.home.map(z) - P.away.map(z)).values, 'win': (P.home_score > P.away_score).values.astype(float)}))
    return pd.concat(o).dropna()


def test():
    d = table(); d = d[d.done & d.date.notna()]; tr, te = d[d.season <= 2018], d[d.season.between(2019, 2025)]; nw = d[d.season == NOW]; ll = lambda p, y: -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    sets = {'home team every time': ['one'], 'goals so far': ['one', 'gd'], 'expected goals so far': ['one', 'xg'], 'players': ['one', 'players'], 'players, goalie': ['one', 'players', 'goalie'], 'without players': [x for x in X if x != 'players'], 'without goalie': [x for x in X if x != 'goalie'], 'without rest': X[:5], 'everything': X, 'everything, knowing who dressed': NEAR}; R = {}
    for k, c in sets.items():
        b = fit(tr, c); p = prob(te, c, b); q = prob(nw, c, b); R[k] = {'picked right %': 100 * np.mean((p > .5) == te.win), 'log loss': ll(p, te.win), 'Brier': np.mean((p - te.win) ** 2), '2026 right %': 100 * np.mean((q > .5) == nw.win), '2026 log loss': ll(q, nw.win), 'n': len(te)}
    print('games fitted', len(tr), 'checked', len(te), 'this season', len(nw)); print(pd.DataFrame(R).T.round(4).to_string()); b = fit(tr, X); p = prob(te, X, b); print('weights', dict(zip(X, b.round(3)))); cal = pd.DataFrame({'p': p, 'y': te.win.values}).groupby(pd.cut(p, [0, .35, .4, .45, .5, .55, .6, .65, .7, 1])).agg(said=('p', 'mean'), won=('y', 'mean'), n=('y', 'size')); print(cal.round(3).to_string())
    G = pd.read_parquet(OUT / '_pregame.parquet'); res = {}; q = playoff_games(d, G, b)
    for lab, m in (('to 2018', q.season <= 2018), ('2019-25', q.season >= 2019), ('all', q.season > 0)):
        c = fit(q[m], ['one', 'edge'], 0.); r = q[m]; se = 1 / np.sqrt((r.edge ** 2 * .24).sum()); print('playoff games', lab, len(r), 'home edge', c[0].round(2), 'how much of the regular-season gap holds', c[1].round(2), '+-', se.round(2), 'right', np.mean(((c[0] + r.edge * c[1]) > 0) == r.win).round(3))
    for sd in (0., .1, .15, .2, .3):                                # how far a team's true strength may be from its estimate
        o = pd.concat([race(T, d, G, b, sd) for T in (2013, 2014, 2015, 2016, 2017, 2018)]); y = o.made; q = o.playoffs.clip(.002, .998); res[sd] = [ll(q, y), np.mean((o.final_pts - o.points) ** 2) ** .5, np.mean((o.final_pts >= o.p10) & (o.final_pts <= o.p90))]
    print('team uncertainty, picked on 2013-18: log loss, points error, share inside 80% range'); print(pd.DataFrame(res, index=['ll', 'rmse', 'cover']).T.round(3).to_string()); sd = min(res, key=lambda s: abs(res[s][2] - .8) + 5 * max(res[s][0] - min(v[0] for v in res.values()) - .002, 0))      # honest ranges, at no real cost in accuracy
    o = pd.concat([race(T, d, G, b, sd) for T in (2021, 2022, 2023, 2024, 2025)]); y = o.made
    print('checked on 2021-25 from midseason, sd', sd); r = {'Brier ours': np.mean((o.playoffs - y) ** 2), 'Brier in place now': np.mean((o.now_in - y) ** 2), 'log loss': ll(o.playoffs.clip(.002, .998), y), 'points error ours': np.mean((o.final_pts - o.points) ** 2) ** .5, 'points error current pace': np.mean((o.final_pts - o.pace) ** 2) ** .5, 'in 80% range': np.mean((o.final_pts >= o.p10) & (o.final_pts <= o.p90)), 'right side of 50%': np.mean((o.playoffs > .5) == y), 'in place now right': np.mean(o.now_in == y)}; print({k: round(float(v), 3) for k, v in r.items()})
    print(o.groupby(pd.cut(o.playoffs, [-1, .1, .3, .5, .7, .9, 1])).agg(said=('playoffs', 'mean'), made=('made', 'mean'), n=('made', 'size')).round(2).to_string())
    json.dump({'games': {k: {a: float(x) for a, x in v.items()} for k, v in R.items()}, 'calibration': [{'said': a, 'won': c, 'n': int(m)} for a, c, m in cal.values], 'race': {k: float(v) for k, v in r.items()}, 'sd': sd}, open(root / 'output/predict_test.json', 'w'))


def soon(fut, d, g, nxt, cut):
    """Games in the three days after the injury report, from each team's likely lineup and without goalies who are out."""
    W = pickle.load(open(OUT / '_lineup_now.pkl', 'rb')); ids = pd.concat([pd.read_csv(root / f'output/value_{k}.csv', usecols=['name', 'playerId']) for k in ('skaters', 'goalies')]); day, out = L.report(root / f'data/raw/box/injuries_{NOW + 1}.parquet', dict(zip(ids.name.map(L.key), ids.playerId))); f = fut[(fut.date >= day) & (fut.date < day + pd.Timedelta(days=L.AHEAD))]
    b = fit(d[d.done & (d.season < NOW) & d.lineup.notna()], NEAR); w = dict(zip(NEAR, b)); start = g[g.g.notna()].groupby('g').date.max(); hurt = {p for p, q in out.items() if not (p in start.index and start[p] > q)}; v = pd.Series({t: W.worth(W.expect(t, out)) for t in W.last}); z = w['lineup'] * v + w['xg'] * nxt.xg + w['gd'] * nxt.gd + w['goalie'] * usual(g, cut, hurt, W.goalies)
    print('injury report', day.date(), 'games using it', len(f), '| lineup effect by team', {t: round(float(w['lineup'] * (v[t] - W.worth(W.last[t]))), 2) for t in v.index if len(W.expect(t, out)) < len(W.last[t])}); return b[0] + f.home.map(z) - f.away.map(z) + w['b2b'] * f.b2b + w['in6'] * f.in6


def live():
    G = pd.read_parquet(OUT / '_pregame.parquet'); d = table(); b = fit(d[d.done & (d.season < NOW)], X); s = d[d.season == NOW].copy(); g = G[G.season == NOW]; done = s[s.done]; cut = done.date.max(); w = dict(zip(X, b)); sd = json.load(open(root / 'output/predict_test.json'))['sd']; st = standings(done); teams = sorted(st.index); ix = {t: i for i, t in enumerate(teams)}
    last = g[g.date <= cut].sort_values('date'); nxt = g[g.date > cut].sort_values('date').groupby('ab').first(); z = w['players'] * nxt.players + w['xg'] * nxt.xg + w['gd'] * nxt.gd; go = usual(g, cut, now=pickle.load(open(OUT / '_lineup_now.pkl', 'rb')).goalies); z = (z + w['goalie'] * go).reindex(teams); part = pd.DataFrame({**{'s_' + c: w[c] * nxt[c] for c in ('players', 'xg', 'gd')}, 's_goalie': w['goalie'] * go}).reindex(teams); part -= part.mean(); fut = s[~s.done].copy()
    fut['logit'] = b[0] + fut.home.map(z) - fut.away.map(z) + w['b2b'] * fut.b2b + w['in6'] * fut.in6; near = soon(fut, d, g, nxt, cut); fut.loc[near.index, 'logit'] = near; fut['p'] = 1 / (1 + np.exp(-fut.logit)); past = done.copy(); past['p'] = prob(past, X, b)
    # expected score: margin follows the win chance, total follows how open both teams' games have been
    q = d[d.done & (d.season < NOW)]; lz = np.log(prob(q, X, b) / (1 - prob(q, X, b))); m = np.polyfit(lz, q.home_score - q.away_score, 1); av = done.total.mean(); op = pd.concat([done[['home', 'total']].rename(columns={'home': 't'}), done[['away', 'total']].rename(columns={'away': 't'})]).groupby('t').total.agg(lambda v: (v - av).sum() / (len(v) + 40)); fut['tot'] = av + fut.home.map(op) + fut.away.map(op); mg = m[0] * fut.logit + m[1]; fut['hs'], fut['as_'] = (fut.tot + mg) / 2, (fut.tot - mg) / 2
    gm = [(ix[r.home], ix[r.away], r.logit) for r in fut.itertuples()]; st = st.loc[teams]; o = simulate(teams, st.pts, st.rw, st.w, gm, z.values, b[0], done.ot.mean(), sd); o = o.join(st); o['strength'] = 1 / (1 + np.exp(-z)); o['division_name'] = [D_OF[t] for t in teams]; o = o.join(part)          # s_: the parts of a team's strength against an average team, in logits
    o.round(4).to_csv(root / 'output/playoffs.csv', index_label='team'); pd.concat([past.assign(hs=np.nan, as_=np.nan), fut])[['game_id', 'date', 'game_time', 'home', 'away', 'home_score', 'away_score', 'done', 'ot', 'p', 'hs', 'as_', 'b2b']].round(4).to_csv(root / 'output/games.csv', index=False)
    print('through', cut.date(), 'played', len(done), 'to go', len(fut), 'weights', dict(zip(X, b.round(3)))); print(o.sort_values('cup', ascending=False)[['gp', 'pts', 'points', 'p10', 'p90', 'playoffs', 'division', 'cup', 'strength']].round(3).to_string()); print('sums', o[['playoffs', 'round2', 'conf_final', 'final', 'cup']].sum().round(3).to_dict(), 'margin line', m.round(2)); print(fut.head(6)[['date', 'home', 'away', 'p', 'hs', 'as_', 'b2b']].round(2).to_string()); print('this season so far', np.mean((past.p > .5) == past.win).round(3))


if __name__ == '__main__':
    t0 = time.time()
    if mode == 'build':
        with cf.ProcessPoolExecutor(6) as ex:
            new = pd.concat(ex.map(one, ONLY or range(2010, NOW + 1)))
        if ONLY:
            old = pd.read_parquet(OUT / '_pregame.parquet'); new = pd.concat([old[~old.season.isin(ONLY)], new])
        new.to_parquet(OUT / '_pregame.parquet')
    elif mode == 'test':
        test()
    elif mode == 'live':
        live()
    print('seconds', round(time.time() - t0))
