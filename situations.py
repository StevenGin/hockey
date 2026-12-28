"""Player numbers in each manpower situation. Usage: situations.py <project> test | rate   (after presence.py)
Attack rate in a situation = controls + slope x the main model's ratings of who is on + what each skater adds there beyond that.
How far a skater may differ from their main rating is chosen on seasons to 2017 and checked on 2019-20 to 2025-26."""
import sys, time, json
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd, scipy.sparse as sp
import model as M, value as V

W5 = {0: 1., 1: .8, 2: .65, 3: .5, 4: .4}
SITS = ['5v5', '4v4', '3v3', '5v4', '5v3', '4v3', 'pulled']          # attackers v defenders; pulled = extra attacker, net empty behind them
LATE = 3000                                                          # pulled counts from the last ten minutes, by the trailing team
LAMS, SLOPES = [20, 60, 200, 1e9], ['one', 'free']


def season(root, Y, y='flurry'):
    """Rows by situation: attackers, defenders, controls, hours, expected goals, goals."""
    z = np.load(Path(root) / f'data/clean/presence_{Y}.npz'); e = np.load(Path(root) / f'data/clean/pulled_{Y}.npz'); q = V.Y_OF[y]; out = {}
    home = pd.read_parquet(Path(root) / f'data/clean/presence_games_{Y}.parquet').home; k = pd.read_parquet(Path(root) / 'data/clean/rinks.parquet'); adj = np.exp(-home.map(k[k.season == Y].set_index('home').xg).fillna(0).values); z, e = dict(z), dict(e)
    for u in (z, e):                                 # buildings that record more chances (rinks.py)
        u.update({q + s: u[q + s] * adj[u['game']] for s in 'ha'})
    scale = (z['gh'].sum() + z['ga'].sum()) / (z[q + 'h'].sum() + z[q + 'a'].sum())
    def side(z, a, b, k, home, wide=6):
        P = [np.pad(z['p' + t][k], ((0, 0), (0, wide - z['p' + t].shape[1]))) for t in (a, b)]; s = 1 if home else -1; ld = np.clip(z['score'][k] * s, -3, 3) + 3
        c = np.c_[np.ones(k.sum()), np.full(k.sum(), float(home)), np.eye(7)[ld], z['sh' + a][k], z['sh' + b][k], z['mn' + a][k] / 10, z['mn' + b][k] / 10]
        return dict(A=P[0], B=P[1], c=c, w=z['dur'][k] / 3600, x=z[q + a][k].astype(float) * scale, g=z['g' + a][k].astype(float), xa=z[q + b][k].astype(float) * scale, ga=z['g' + b][k].astype(float), n=z['n' + a][k])
    for st in SITS:
        parts = []
        for a, b, home in (('h', 'a', 1), ('a', 'h', 0)):
            if st == 'pulled':
                k = ~e['net' + a] & e['net' + b] & (e['start'] >= LATE) & (e['score'] * (1 if home else -1) < 0) & (e['n' + a] >= e['n' + b]) & (e['dur'] > 0)
                parts.append(side(e, a, b, k, home))
            else:
                k = (z['n' + a] == int(st[0])) & (z['n' + b] == int(st[2])) & (z['dur'] > 0); parts.append(side(z, a, b, k, home))
        out[st] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        if st == 'pulled':
            out[st]['c'] = np.c_[out[st]['c'], out[st]['n'] == 5, out[st]['n'] <= 4]
    return out


def onoff(r, ids):
    m = len(r['w']); X = []
    for Q in (r['A'], r['B']):
        i, j = np.nonzero(Q); p = np.searchsorted(ids, Q[i, j]); p = np.minimum(p, len(ids) - 1); ok = ids[p] == Q[i, j]
        X.append(sp.csr_matrix((np.ones(ok.sum()), (i[ok], p[ok])), (m, len(ids))))
    return X


def base(f, ids, st):
    """The main model's rating of each skater for this situation: as attacker, as defender (positive = prevents)."""
    b = V.vector(f, ids).reshape(4, -1); up = st in ('5v4', '5v3', '4v3')
    return (b[2], -b[3]) if up else (b[0], -b[1])


def solve(S, f, ids, st, lam, slope):
    """S = {season: rows}, weights by recency. Returns each skater's rate as attacker and as defender, and the slopes."""
    Y = max(S); a, d = base(f, ids, st); n = len(ids); G = None
    for y, r in S.items():
        XA, XB = onoff(r, ids); w = r['w'] * W5[Y - y]; s = np.c_[XA @ a, -(XB @ d)]
        X = sp.hstack([XA, -XB, sp.csr_matrix(np.c_[s, r['c']])]).tocsr(); g = X.T @ X.multiply(w[:, None]).tocsr(); v = X.T @ (r['x'] * W5[Y - y])
        G = (G[0] + g, G[1] + v) if G else (g, v)
    N, v = G[0].toarray(), G[1]; k = np.arange(2 * n, 2 * n + 2); p0 = np.zeros(len(v)); p0[k] = 1
    L = np.r_[np.full(2 * n, float(lam)), [1e9 if slope == 'one' else 5.] * 2, np.full(len(v) - 2 * n - 2, .1)]
    b = p0 + np.linalg.solve(N + np.diag(L), v - N @ p0)
    return a * b[k[0]] + b[:n], d * b[k[1]] + b[n:2 * n], b[k]


def one(Y):
    """Ratings from seasons to Y, scored on what happened in season Y+1 in each situation, after removing the controls."""
    D = V.load(root); f = V.fit(D, Y); D.pop('_cross'); S = {y: season(root, y) for y in range(max(2009, Y - 4), Y + 2)}; out = {}
    for st in SITS:
        t = S[Y + 1][st]; ids = np.unique(np.concatenate([np.unique(np.r_[S[y][st]['A'].ravel(), S[y][st]['B'].ravel()]) for y in S])); ids = ids[ids > 0]
        XA, XB = onoff(t, ids); w, sw = t['w'], np.sqrt(t['w'])[:, None]; C = t['c'] * sw
        res = lambda q: q * sw[:, 0] - C @ np.linalg.lstsq(C, q * sw[:, 0], rcond=None)[0]
        yx, yg = res(t['x'] / w), res(t['g'] / w)
        for lam in LAMS:
            if st == '5v5' and lam not in (200, 1e9):
                continue
            for sl in SLOPES:
                a, d, b = solve({y: S[y][st] for y in S if y <= Y}, f, ids, st, lam, sl); p = res(XA @ a - XB @ d)
                out[st, lam, sl] = np.array([p @ yx, p @ p, yx @ yx, p @ yg, yg @ yg, w.sum()] + list(b))
        q = XA.multiply(w[:, None]).tocsr(); hrs = np.asarray(q.sum(0)).ravel()
    return Y, out


if __name__ == '__main__' and sys.argv[2] == 'test':
    import concurrent.futures as cf
    t0 = time.time()
    with cf.ProcessPoolExecutor(5) as ex:
        R = dict(ex.map(one, range(2010, 2026)))
    T = []
    for lab, ys in (('train', range(2010, 2017)), ('test', range(2018, 2025)), ('2026', [2025])):
        for key in R[2010]:
            s = sum(R[y][key] for y in ys); r = lambda q: 100 * q[0] / np.sqrt(q[1] * q[2])
            T.append(dict(part=lab, sit=key[0], lam=key[1], slope=key[2], xg=r(s), goals=100 * s[3] / np.sqrt(s[1] * s[4]), hours=s[5] / len(ys),
                          beats=sum(r(R[y][key]) > r(R[y][key[0], 1e9, 'one']) for y in ys), positive=sum(R[y][key][0] > 0 for y in ys), s_off=s[6] / len(ys), s_def=s[7] / len(ys)))
    T = pd.DataFrame(T); T.to_csv(root / 'output/situation_test.csv', index=False)
    print(T.pivot_table(index=['sit', 'lam', 'slope'], columns='part', values=['xg', 'goals'], sort=False).round(2).to_string())
    print(T[T.part == 'test'][['sit', 'lam', 'slope', 'hours', 'beats', 'positive', 's_off', 's_def']].round(2).to_string(index=False)); print('seconds', round(time.time() - t0))

# Chosen on seasons to 2017 (1e9 = no difference from the main rating held up)
PICK = {'5v5': 1e9, '4v4': 60, '3v3': 20, '5v4': 20, '5v3': 1e9, '4v3': 20, 'pulled': 1e9}
# Each player's own view: (rows to use, attacking or defending side is rated, name)
VIEW = [('5v5', 'both', '5v5'), ('4v4', 'both', '4v4'), ('3v3', 'both', '3v3'), ('5v4', 'off', '5v4'), ('5v3', 'off', '5v3'), ('4v3', 'off', '4v3'),
        ('5v4', 'def', '4v5'), ('5v3', 'def', '3v5'), ('4v3', 'def', '3v4'), ('pulled', 'off', 'Own goalie pulled'), ('pulled', 'def', 'Their goalie pulled')]

if __name__ == '__main__' and sys.argv[2] == 'rate':
    Y = 2026; D = V.load(root); f = V.fit(D, Y); S = {y: season(root, y) for y in range(Y - 4, Y + 1)}; T = []
    F = D['skaters'][D['skaters'].season == Y].groupby('playerId').F.first()
    for st, side, name in VIEW:
        ids = np.unique(np.concatenate([np.r_[S[y][st]['A'].ravel(), S[y][st]['B'].ravel()] for y in S])); ids = ids[ids > 0]
        a, d, _ = solve({y: S[y][st] for y in S}, f, ids, st, PICK[st], 'one'); r = S[Y][st]; XA, XB = onoff(r, ids)
        X, me = (XB, d) if side == 'def' else (XA, a)
        t = pd.DataFrame({'playerId': ids, 'h': X.T @ r['w'], 'xf': X.T @ (r['xa'] if side == 'def' else r['x']), 'xa': X.T @ (r['x'] if side == 'def' else r['xa']), 'gf': X.T @ (r['ga'] if side == 'def' else r['g']), 'ga': X.T @ (r['g'] if side == 'def' else r['ga'])})
        t['offense'] = a if side != 'def' else np.nan; t['prevented'] = d if side != 'off' else np.nan
        t = t[(t.h > 0) & t.playerId.isin(F.index)]; g = t.playerId.map(F)
        for k in ('offense', 'prevented'):
            t[k] -= (t[k] * t.h).groupby(g).transform('sum') / t.h.groupby(g).transform('sum')
        t['net'] = t.offense.fillna(0) + t.prevented.fillna(0); t['worth'] = t.net * t.h; t['minutes'] = t.h * 60
        t['xf60'], t['xa60'] = t.xf / t.h, t.xa / t.h; t['small'] = t.minutes < {'5v5': 200, '5v4': 40, '4v5': 40}.get(name, 15); t['sit'] = name; T.append(t)
        print(name, len(t), 'players', round(t.minutes.sum()), 'player minutes | xG for, against per 60', round(t.xf.sum() / t.h.sum(), 2), round(t.xa.sum() / t.h.sum(), 2), '| sd of net', round(t.net[~t.small].std(), 2))
    T = pd.concat(T); q = T.assign(big=~T.small).groupby('playerId'); a = q[['h', 'xf', 'xa', 'gf', 'ga', 'worth', 'minutes']].sum()          # every situation together: worth adds up, net is worth per 60 minutes
    a['offense'], a['prevented'] = ((T[k].fillna(0) * T.h).groupby(T.playerId).sum() / a.h for k in ('offense', 'prevented')); a['net'] = a.worth / a.h; a['xf60'], a['xa60'] = a.xf / a.h, a.xa / a.h; a['small'] = a.minutes < 200; a['sit'] = 'All situations'
    assert np.allclose(a.offense + a.prevented, a.net); T = pd.concat([a.reset_index(), T]); nm = pd.read_csv(root / 'output/value_skaters.csv', index_col='playerId')[['name', 'team', 'position']]; T = T.join(nm, on='playerId'); assert T.name.notna().all()
    T.drop(columns=['h', 'xf', 'xa']).round(3).to_csv(root / 'output/value_situations.csv', index=False, encoding='utf-8-sig')
    for name in ['All situations'] + [v[2] for v in VIEW]:
        q = T[(T.sit == name) & ~T.small].nlargest(5, 'worth'); print(name, '|', '; '.join(f'{a} {b:+.2f}/60 {c:.0f}m' for a, b, c in zip(q.name, q.net, q.minutes)))
