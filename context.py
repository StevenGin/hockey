"""Do rest, back-to-backs, travel, hits and absences help? Usage: context.py <project> build | games | players
build:   schedule (rest, travel), hits given and taken, and missed games, from SportsDataverse play-by-play (CC BY 4.0).
games:   added to a prediction from player ratings (earlier seasons only) for each game. Effects fitted to 2018, checked on 2019-25.
players: hits, blocks, takeaways, giveaways and missed games added to the starting estimate of each player's rating.
Missed games stand in for injuries: there is no injury report in the data, so rest, scratches and suspensions count too."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import model as M, value as V
OUT = root / 'data/clean'
# Arena city: latitude, longitude, hours from Eastern
CITY = {'Anaheim': (33.8, -117.9, -3), 'Arizona': (33.5, -112.1, -2), 'Phoenix': (33.5, -112.1, -2), 'Atlanta': (33.8, -84.4, 0), 'Boston': (42.4, -71.1, 0), 'Buffalo': (42.9, -78.9, 0), 'Calgary': (51.0, -114.1, -2), 'Canadiens': (45.5, -73.6, 0), 'Montr': (45.5, -73.6, 0),
        'Carolina': (35.8, -78.7, 0), 'Chicago': (41.9, -87.7, -1), 'Colorado': (39.7, -105.0, -2), 'Columbus': (40.0, -83.0, 0), 'Dallas': (32.8, -96.8, -1), 'Detroit': (42.3, -83.1, 0), 'Edmonton': (53.5, -113.5, -2), 'Florida': (26.2, -80.3, 0), 'Los Angeles': (34.0, -118.3, -3),
        'Minnesota': (44.9, -93.1, -1), 'Nashville': (36.2, -86.8, -1), 'New Jersey': (40.7, -74.2, 0), 'New York Islanders': (40.7, -73.6, 0), 'New York Rangers': (40.8, -74.0, 0), 'Ottawa': (45.3, -75.9, 0), 'Philadelphia': (39.9, -75.2, 0), 'Pittsburgh': (40.4, -80.0, 0), 'San Jose': (37.3, -121.9, -3),
        'Seattle': (47.6, -122.4, -3), 'St. Louis': (38.6, -90.2, -1), 'Tampa': (27.9, -82.5, 0), 'Toronto': (43.6, -79.4, 0), 'Utah': (40.8, -111.9, -2), 'Vancouver': (49.3, -123.1, -3), 'Vegas': (36.1, -115.2, -3), 'Washington': (38.9, -77.0, 0), 'Winnipeg': (49.9, -97.1, -1)}


def city(name):
    return next(v for k, v in CITY.items() if name.startswith(k))


def build(Y):
    g = pd.read_parquet(OUT / f'presence_games_{Y}.parquet'); e = pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{Y + 1}.parquet', columns=['game_id', 'game_date', 'event_type', 'event_player_1_id', 'event_player_2_id'])
    g['date'] = pd.to_datetime(g.game_id.map(e.drop_duplicates('game_id').set_index('game_id').game_date)); g['gi'] = np.arange(len(g))
    T = pd.concat([g.assign(team=g[a], opp=g[b], home=int(a == 'home')) for a, b in (('home', 'away'), ('away', 'home'))]).sort_values(['team', 'date', 'game_id']); k = T.groupby('team')
    c = np.array([city(x) for x in np.where(T.home == 1, T.team, T.opp)]); la, lo = np.radians(c[:, 0]), np.radians(c[:, 1]); T['tz'] = c[:, 2]; first = k.cumcount().values == 0
    la0, lo0 = np.r_[la[0], la[:-1]], np.r_[lo[0], lo[:-1]]; km = 12742 * np.arcsin(np.sqrt(np.sin((la - la0) / 2) ** 2 + np.cos(la) * np.cos(la0) * np.sin((lo - lo0) / 2) ** 2)); T['km'] = np.where(first, 0, km)
    T['rest'] = k.date.diff().dt.days.clip(1, 6).fillna(6); T['b2b'] = (T.rest == 1).astype(int); T['east'] = np.where(first, 0, T.tz - np.r_[0, T.tz.values[:-1]])
    T['in6'] = sum(((T.date - k.date.shift(i)).dt.days <= 6).astype(int) for i in range(1, 5)); T['km7'] = T.km + sum(np.where((T.date - k.date.shift(i)).dt.days <= 6, k.km.shift(i).fillna(0), 0) for i in range(1, 4)); T['road'] = (T.home == 0).astype(int) * (1 + (k.home.shift(1) == 0).astype(int) + ((k.home.shift(1) == 0) & (k.home.shift(2) == 0)).astype(int))
    T['no'] = k.cumcount(); T['season'] = Y
    z = np.load(OUT / f'presence_{Y}.npz'); P = []
    for a, t in (('h', 'home'), ('a', 'away')):
        i, j = np.nonzero(z['p' + a]); P.append(pd.DataFrame({'playerId': z['p' + a][i, j], 'gi': z['game'][i], 'team': g[t].values[z['game'][i]], 'h': (z['dur'] / 3600)[i]}))
    P = pd.concat(P).groupby(['playerId', 'team', 'gi'], as_index=False).h.sum().merge(T[['team', 'gi', 'no', 'date', 'game_id']], on=['team', 'gi']); hit = e[e.event_type == 'HIT']
    for nm, col in (('hits', 'event_player_1_id'), ('taken', 'event_player_2_id')):
        q = hit.dropna(subset=[col]).groupby(['game_id', col]).size(); P[nm] = q.reindex(pd.MultiIndex.from_arrays([P.game_id, P.playerId.astype(float)])).fillna(0).values
    P = P.sort_values(['playerId', 'date', 'game_id']); k = P.groupby('playerId'); same = k.team.shift(1) == P.team; gap = np.where(same, P.no - k.no.shift(1) - 1, 0); P['missed'] = np.nan_to_num(gap)
    P['out'] = np.where(P.missed >= 5, P.missed, 0); P['since'] = 99; run = (P.out > 0).groupby(P.playerId).cumsum(); m = run > 0; P.loc[m, 'since'] = P[m].groupby([P.playerId[m], run[m]]).cumcount()
    P['taken3'] = k.taken.transform(lambda q: q.shift(1).rolling(3, min_periods=1).sum()).fillna(0); P['season'] = Y
    return T, P


def gamefit():
    sys.argv[2:] = ['x']; from teams import games
    return games


def one(T):
    """Per game: what the players on the ice, rated on earlier seasons, imply for the goal and expected-goal difference."""
    games = gamefit(); D = V.load(root); f = V.fit(D, T - 1); G, U = games(T); ids = np.unique(U.playerId); r = V.vector(f, ids).reshape(4, -1) * np.array([1, -1, 1, -1])[:, None]; k = np.searchsorted(ids, U.playerId)
    U['p'] = (r[0] + r[1])[k] * U.evh; U['net'] = (r[0] + r[1])[k]; p = U.groupby(['team', 'gi']).p.sum()
    z = np.load(OUT / f'presence_{T}.npz'); n = z['game'].max() + 1; ev = z['nh'] == z['na']; e = {}
    for nm, q in (('xg', 'f'), ('goals', 'g')):
        e[nm] = np.bincount(z['game'], (z[q + 'h'] - z[q + 'a']) * ev, n)
    G = G.merge(p.rename('p').reset_index(), on=['team', 'gi']); G['season'] = T; sg = np.where(G.team == pd.read_parquet(OUT / f'presence_games_{T}.parquet').home.values[G.gi], 1, -1)
    for nm in e:
        G['ev_' + nm] = e[nm][G.gi] * sg
    return G.drop(columns=['no', 'of'])


def games_test():
    S = pd.read_parquet(OUT / '_schedule.parquet'); P = pd.read_parquet(OUT / '_playergames.parquet')
    with cf.ProcessPoolExecutor(5) as ex:
        G = pd.concat(ex.map(one, range(2011, 2027)))
    B = P.assign(back=(P.since <= 3) * P.h, hurt=P.taken3 * P.h).groupby(['season', 'team', 'gi'])[['back', 'hurt', 'h']].sum(); B['back'] /= B.h; B['hurt'] /= B.h
    G = G.merge(S.drop(columns=['game_id']), on=['season', 'team', 'gi']).merge(B[['back', 'hurt']].reset_index(), on=['season', 'team', 'gi']); G.to_parquet(OUT / '_context_games.parquet')
    G['far'] = G.km / 1000; G['week'] = G.km7 / 1000; G['long'] = (G.rest >= 4).astype(int); G['b2b_far'] = G.b2b * G.far; G['trip'] = (G.road == 3).astype(int); G['shift_e'] = G.east.clip(lower=0); G['shift_w'] = -G.east.clip(upper=0)
    base = ['p']; sets = {'back-to-backs': ['b2b'], 'rest days': ['b2b', 'long', 'in6'], 'travel': ['far', 'week', 'trip', 'shift_e', 'shift_w'], 'rest and travel': ['b2b', 'long', 'in6', 'b2b_far', 'far', 'week', 'trip', 'shift_e', 'shift_w'], 'players just back from 5+ missed': ['back'], 'hits taken, last three games': ['hurt']}
    cols = base + sorted({c for v in sets.values() for c in v}); H, A = G[G.home == 1].set_index(['season', 'gi']), G[G.home == 0].set_index(['season', 'gi']); X = H[cols] - A[cols].reindex(H.index); X['one'] = 1.; X = X.fillna(0); s = X.index.get_level_values(0); tr, te = (s <= 2018) | False, (s >= 2019) & (s <= 2025)
    for y in ('ev_xg', 'ev_goals', 'xd', 'gd'):
        v = H[y].values; o = {}
        def fit(c):
            b = np.linalg.lstsq(X.loc[tr, c].values, v[tr], rcond=None)[0]; return X[c].values @ b, b
        p0, _ = fit(['one', 'p']); print(y, 'games fitted', tr.sum(), 'checked', te.sum(), '| players only: r', round(np.corrcoef(p0[te], v[te])[0, 1], 4))
        for nm, c in sets.items():
            p, b = fit(['one', 'p'] + c); d = (v - p0) ** 2 - (v - p) ** 2; q = d[te]; res = v[tr] - p[tr]; W = X.loc[tr, ['one', 'p'] + c].values; se = np.sqrt(np.diag(np.linalg.inv(W.T @ W)) * res.var())
            print(f"   + {nm:34s} r {np.corrcoef(p[te], v[te])[0, 1]:.4f}  error cut {100 * q.mean() / ((v - p0)[te] ** 2).mean():.3f}% (t {q.mean() / q.std() * np.sqrt(len(q)):.1f})  effects " + ', '.join(f'{a} {x:+.3f} (t {x / e:.1f})' for a, x, e in zip(c, b[2:], se[2:])))


EXTRA = ['hits', 'taken', 'blocks', 'takeaways', 'giveaways', 'missed']
VARS = {'now': [], '+ hits given': ['hits'], '+ hits given and taken': ['hits', 'taken'], '+ blocks': ['blocks'], '+ takeaways, giveaways': ['takeaways', 'giveaways'], '+ missed games': ['missed'], '+ everything': EXTRA[:5], 'rest only': [], '+ everything, rest': EXTRA[:5]}


def ptest(Y):
    from test_value import pieces
    D = V.load(root); s = V.cross(D, Y + 1); n4 = 4 * len(s['ids']); o = {}
    for nm, c in VARS.items():
        f = V.fit(D, Y, dict(extra=tuple(c), rest='rest' in nm)); b = V.vector(f, s['ids']); o[nm] = {y: pieces(s['N'], s['v'][y], s['yy'][y], b, n4) for y in ('flurry', 'goals')}
    return Y, o


if __name__ == '__main__':
    t0 = time.time(); mode = sys.argv[2]
    if mode == 'build':
        with cf.ProcessPoolExecutor(6) as ex:
            only = [int(y) for y in sys.argv[3:]]; R = list(ex.map(build, only or range(2009, 2027)))
        S, P = pd.concat([a for a, _ in R], ignore_index=True), pd.concat([b for _, b in R], ignore_index=True)
        if only:                                             # keep the other seasons as they are
            S, P = (pd.concat([o[~o.season.isin(only)], q], ignore_index=True) for o, q in ((pd.read_parquet(OUT / '_schedule.parquet'), S), (pd.read_parquet(OUT / '_playergames.parquet'), P)))
        S.to_parquet(OUT / '_schedule.parquet'); P.to_parquet(OUT / '_playergames.parquet')
        print(S.groupby('season')[['b2b', 'km', 'rest', 'in6']].mean().round(2).iloc[::4].to_string()); print('km per team-season', (S[S.season == 2024].groupby('team').km.sum()).describe().round(0).to_dict()); print('games back after 5+ missed', (P.since == 0).sum(), 'hits per player game', P.hits.mean().round(2), P.taken.mean().round(2))
        n = P.groupby(['season', 'playerId']); q = n[['hits', 'taken', 'h']].sum(); q['gone'] = n.out.sum(); q.reset_index().to_parquet(OUT / 'physical.parquet')
    elif mode == 'games':
        games_test()
    else:
        from test_value import r
        with cf.ProcessPoolExecutor(5) as ex:
            R = dict(ex.map(ptest, range(2010, 2026)))
        for lab, ys in (('to 2017', range(2010, 2017)), ('2019-25', range(2018, 2025)), ('2026', [2025])):
            print(lab); print(pd.DataFrame({nm: {**{y: r(sum(R[Y][nm][y] for Y in ys)) for y in ('flurry', 'goals')}, **{y + ' seasons better': sum(r(R[Y][nm][y]) > r(R[Y]['now'][y]) for Y in ys) for y in ('flurry', 'goals')}} for nm in VARS}).T.round(3).to_string())
    print('seconds', round(time.time() - t0))
