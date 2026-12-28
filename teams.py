"""Teams ranked by adding up their players. Usage: teams.py <project> test | rate   (rate needs rate_all.py first)
test: player ratings from earlier seasons only + who played in a team's first half -> results in its second half."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M, value as V


def games(Y):
    """One row per team and game with goals and expected goals (all play to the end of overtime), and who played how long."""
    z = np.load(root / f'data/clean/presence_{Y}.npz'); p = np.load(root / f'data/clean/pulled_{Y}.npz'); g = pd.read_parquet(root / f'data/clean/presence_games_{Y}.parquet')
    n = len(g); tot = {k: np.bincount(z['game'], z[k], n) + np.bincount(p['game'], p[k], n) for k in ('fh', 'fa', 'gh', 'ga')}
    G = pd.concat([pd.DataFrame({'gi': np.arange(n), 'game_id': g.game_id, 'team': g[a], 'xd': tot['f' + b] - tot['f' + c], 'gd': tot['g' + b] - tot['g' + c]}) for a, b, c in (('home', 'h', 'a'), ('away', 'a', 'h'))])
    G = G.sort_values('game_id'); G['no'] = G.groupby('team').cumcount(); G['of'] = G.groupby('team').team.transform('size')
    U = []
    for a, b, t in (('h', 'a', 'home'), ('a', 'h', 'away')):
        d, na, nb = z['dur'] / 3600, z['n' + a], z['n' + b]; i, j = np.nonzero(z['p' + a])
        U.append(pd.DataFrame({'playerId': z['p' + a][i, j], 'gi': z['game'][i], 'team': g[t].values[z['game'][i]], 'evh': (d * (na == nb))[i], 'pph': (d * (na > nb))[i], 'pkh': (d * (na < nb))[i]}))
    return G, pd.concat(U).groupby(['team', 'gi', 'playerId'], as_index=False).sum()


def penalties(D, Y):
    e = M.wsum(M.window(pd.read_parquet(root / 'data/clean/extras.parquet'), Y), ['took', 'drew']); h = M.wsum(M.window(D['skaters'][D['skaters'].situation == 'all'], Y), ['icetime']).icetime / 3600
    e = e.reindex(h.index).fillna(0); net = e.drew - e.took; return .198 * (net - net.sum() / h.sum() * h) / (h + 10)


# A team's extra power-play and penalty-kill time is mostly luck: share of the gap to average that lasts, from half seasons to 2018
KEEP = {'pph': .32, 'pkh': .45}


def one(T):
    D = V.load(root); f = V.fit(D, T - 1); G, U = games(T); pen = penalties(D, T - 1); gl = M.rate_goalies(D, T - 1); fin = M.finishing(D, T - 1)
    first = G[G.no < G.of / 2]; second = G[G.no >= G.of / 2]; n1 = first.groupby('team').size()
    u = U.merge(first[['team', 'gi']], on=['team', 'gi']).groupby(['team', 'playerId'])[['evh', 'pph', 'pkh']].sum().reset_index(); ids = u.playerId.values
    r = V.vector(f, np.unique(ids)).reshape(4, -1) * np.array([1, -1, 1, -1])[:, None]; k = np.searchsorted(np.unique(ids), ids)
    u['off'], u['deff'] = r[0][k] * u.evh, r[1][k] * u.evh; u['pp'] = r[2][k] * u.pph; u['pk'] = r[3][k] * u.pkh; u['pen'] = pen.reindex(ids).fillna(0).values * (u.evh + u.pph + u.pkh); u['fin'] = fin.reindex(ids).fillna(0).values * (u.evh + u.pph + u.pkh)
    P = u.groupby('team')[['off', 'deff', 'pp', 'pk', 'pen', 'fin']].sum().div(n1, axis=0)
    for c, h in (('pp', 'pph'), ('pk', 'pkh')):
        m = u.groupby('team')[h].sum() / n1; P[c + '_w'] = P[c] * (m.mean() + KEEP[h] * (m - m.mean())) / m
    # Goalies: shots faced in the first half say who plays; the rating comes from earlier seasons
    s = pd.read_parquet(root / 'data/clean/shots.parquet', filters=[('season', '==', T)], columns=['game_id', 'team', 'goalieIdForShot', 'shotOnEmptyNet']); s = s[s.goalieIdForShot > 0]
    q = G.assign(short=G.game_id % 100000); home = q.drop_duplicates('gi').set_index('short'); pg = pd.read_parquet(root / f'data/clean/presence_games_{T}.parquet'); pg.index = pg.game_id % 100000
    s = s[s.game_id.isin(pg.index)]; s['def'] = np.where(s.team == 'HOME', pg.away.reindex(s.game_id), pg.home.reindex(s.game_id))
    ft = set(zip(first.team, first.game_id % 100000)); s = s[[x in ft for x in zip(s['def'], s.game_id)]]
    c = s.groupby(['def', 'goalieIdForShot']).size(); low = gl.gsax60[gl.hrs < 40].mean(); v = gl.gsax60.reindex(c.index.get_level_values(1).astype(int)).fillna(low).values
    P['goalie'] = (c * v).groupby(level=0).sum() / c.groupby(level=0).sum()
    P['skaters'] = P[['off', 'deff', 'pp', 'pk', 'pen']].sum(axis=1); P['players'] = P.skaters + P.goalie; P['with_fin'] = P.players + P.fin; P['players_w'] = P.players - P.pp - P.pk + P.pp_w + P.pk_w
    O = first.groupby('team')[['xd', 'gd']].mean().add_suffix('_first').join(second.groupby('team')[['xd', 'gd']].mean().add_suffix('_rest'))
    try:
        L = games(T - 1)[0].groupby('team')[['xd', 'gd']].mean().add_suffix('_last'); O = O.join(L)
    except FileNotFoundError:
        pass
    X = P.join(O); return (X - X.mean()).assign(season=T).reset_index()


if __name__ == '__main__' and sys.argv[2] == 'test':
    import concurrent.futures as cf
    t0 = time.time()
    with cf.ProcessPoolExecutor(5) as ex:
        R = pd.concat(ex.map(one, range(2011, 2026)))
    R.to_csv(root / 'output/team_test_rows.csv', index=False); tr, te = R[R.season <= 2017].fillna(0), R[R.season >= 2019].fillna(0)
    sets = {'goals so far': ['gd_first'], 'expected goals so far': ['xd_first'], 'last season goals': ['gd_last'], 'last season expected goals': ['xd_last'], 'skaters only': ['skaters'], 'players': ['players'], 'players, penalty time pulled in': ['players_w'], 'players + expected goals so far': ['players', 'xd_first'], 'players + goals so far': ['players', 'gd_first']}
    rng = np.random.default_rng(0); se = sorted(te.season.unique())
    for y in ('xd_rest', 'gd_rest'):
        P = {}
        print(y, 'sd', te[y].std().round(3))
        for k, c in sets.items():
            b = np.linalg.lstsq(tr[c].values, tr[y].values, rcond=None)[0]; P[k] = te[c].values @ b
            print(f"  {k:34s} r {np.corrcoef(P[k], te[y])[0, 1]:.3f}  rmse {np.sqrt(np.mean((P[k] - te[y]) ** 2)):.3f}  slopes {b.round(2)}  by season {[round(float(np.corrcoef(P[k][te.season == s], te[y][te.season == s])[0, 1]), 2) for s in se]}")
    print('spread of player sums, sd', te[['off', 'deff', 'pp', 'pk', 'pen', 'goalie', 'skaters', 'players']].std().round(3).to_dict()); print('seconds', round(time.time() - t0))

if __name__ == '__main__' and sys.argv[2] == 'rate':
    Y = 2026; G, U = games(Y); s = pd.read_csv(root / 'output/value_skaters.csv', index_col='playerId'); g = pd.read_csv(root / 'output/value_goalies.csv', index_col='playerId')
    ab = U.assign(ab=U.playerId.map(s.team)).groupby('team').ab.agg(lambda q: q.value_counts().index[0]); assert ab.is_unique and len(ab) == 32
    res = G.groupby('team').agg(gp=('gi', 'size'), xg_diff=('xd', 'mean'), goal_diff=('gd', 'mean')); res['name'] = res.index; res.index = ab[res.index]
    s['share'] = s.gp / s.team.map(res.gp); s['F'] = s.position != 'D'; kinds = ['off82', 'def82', 'ppv', 'pkv', 'penv', 'finishing']
    mins = (s.evh / s.gp * s.share).groupby([s.team, s.F]).sum(); fix = mins.groupby(level=1).transform('mean') / mins          # injuries and trades: every team gets the same total ice time
    s['k'] = s.share * fix.reindex(pd.MultiIndex.from_arrays([s.team, s.F])).values
    for c, h in (('ppv', 'pph'), ('pkv', 'pkh')):                         # penalty luck: most of a team's extra special-teams time is not expected to last
        m = U.groupby('team')[h].sum(); m = m / G.groupby('team').size(); m.index = ab[m.index]; s[c] *= s.team.map((m.mean() + KEEP[h] * (m - m.mean())) / m)
    T = s[kinds].mul(s.k, axis=0).groupby(s.team).sum().rename(columns={'off82': 'offense', 'def82': 'prevented', 'ppv': 'power_play', 'pkv': 'penalty_kill', 'penv': 'penalties'})
    T['goalies'] = (g.saved50 / 50 * 82 * g.minutes).groupby(g.team).sum() / g.minutes.groupby(g.team).sum()
    # each player's part of the total, in wins: 6 goals to a win. What an average team's players add is taken off by ice time, so a team's parts add up to its total
    parts = s[kinds].mul(s.k, axis=0).sum(axis=1); ice = s.k * s.toi; a = pd.DataFrame({'team': s.team, 'goals': parts - T.drop(columns='goalies').sum(axis=1).mean() * ice / ice.groupby(s.team).transform('sum')})
    ice = g.minutes / g.minutes.groupby(g.team).transform('sum'); b = pd.DataFrame({'team': g.team, 'goals': (g.saved50 / 50 * 82 - T.goalies.mean()) * ice}); A = pd.concat([a, b]); A['wins'] = A.goals / 6; A.index.name = 'playerId'; print('average team before centring, goals', T.mean().sum().round(2))
    T = T - T.mean(); T['total'] = T.sum(axis=1); assert np.allclose(A.groupby('team').goals.sum().reindex(T.index), T.total); A[['team', 'wins']].round(4).to_csv(root / 'output/value_shares.csv'); T = T.join(res); T['xg_diff'] *= 82; T['goal_diff'] *= 82; T['rank'] = T.total.rank(ascending=False).astype(int)
    T['best'] = [s[(s.team == t) & ~s.small].nlargest(1, 'value').name.iloc[0] for t in T.index]
    T.sort_values('rank').round(2).to_csv(root / 'output/value_teams.csv', index_label='team', encoding='utf-8-sig'); print(T.sort_values('rank').round(1).to_string()); print('minutes fix', fix.min().round(2), fix.max().round(2), '| correlation with xG diff, goal diff', T.total.corr(T.xg_diff).round(2), T.total.corr(T.goal_diff).round(2))
