"""What a skater's recent path says about later seasons, on top of rating, age and position (growth.py).
Small decision trees learn from the last three seasons' ratings, ice time, scoring and chances what the simple projection missed,
judged directly on the chances for and against while each player was on the ice one to five seasons later.
Players on the way up tend to give part of it back, so this is not a straight line through past seasons.
Usage: trajectory.py <project>          fit, print a test on later seasons, save the trees
       trajectory.py <project> live     adjustments for this season's players, data/clean/_trajectory.csv"""
import sys, pickle
from pathlib import Path
root = Path(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else ''; sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V, growth as G, aging as A
from sklearn.tree import DecisionTreeRegressor
OUT = root / 'data/clean'; NOW = 2026; TREES, STEP = 40, .05
KEYS = ['o', 'd', 'po', 'do', 'dd', 'do2', 'dd2', 'toi', 'pts', 'xg', 'dtoi', 'dpts', 'dxg', 'gp', 'new', 'age', 'F']


def rating(T):
    D = V.load(root); f = V.fit(D, T); i = np.asarray(f.index); k = len(i); b = V.vector(f, i); w = G.hours(D, T).reindex(i).fillna(0).values
    F = D['skaters'].drop_duplicates('playerId', keep='last').set_index('playerId').F.reindex(i).fillna(True).values.astype(bool); o, d = b[:k].copy(), -b[k:2 * k]
    for p in (F, ~F):
        o[p] -= np.average(o[p], weights=w[p]); d[p] -= np.average(d[p], weights=w[p])
    s = D['skaters']; a = s[(s.season == T) & (s.situation == 'all')].drop_duplicates('playerId').set_index('playerId').reindex(i); gp = a.games_played
    pd.DataFrame({'F': F, 'o': o, 'd': d, 'po': b[2 * k:3 * k], 'pd': b[3 * k:], 'h': f.h_ev_off.values, 'gp': (gp / gp.max()).values, 'toi': (a.icetime / gp / 1200).values, 'pts': (a.I_F_points / a.icetime * 3600).values, 'xg': (a.I_F_xGoals / a.icetime * 3600).values, 'age': A.ages(i, T).values}, index=i).to_parquet(OUT / f'_path_{T}.parquet')


def features(T, ids):
    a, b, c = (pd.read_parquet(OUT / f'_path_{t}.parquet').reindex(ids) for t in (T, T - 1, T - 2)); kn = ((a.h.fillna(0) >= 15) & a.age.notna()).values; F = a.F.astype('boolean').fillna(True).values.astype(bool)
    had, had2 = (x.h.fillna(0).values >= 15 for x in (b, c)); dif = lambda k, r, m: np.where(m, a[k].values - r[k].values, 0.)
    X = {**{k: a[k] for k in ('o', 'd', 'po', 'toi', 'pts', 'xg', 'gp')}, 'do': dif('o', b, had), 'dd': dif('d', b, had), 'do2': dif('o', c, had2), 'dd2': dif('d', c, had2), 'dtoi': dif('toi', b, had), 'dpts': dif('pts', b, had), 'dxg': dif('xg', b, had), 'new': (~had).astype(float)}
    X = {k: np.nan_to_num(np.asarray(v, float)) * kn for k, v in X.items()}
    for k in ('toi', 'pts', 'xg', 'gp', 'po'):
        for p in (F, ~F):
            m = kn & p; X[k][m] -= X[k][m].mean()
    X['age'] = (np.clip(np.nan_to_num(a.age.values, nan=27), 18, 37) - 27) / 5; X['F'] = F.astype(float); return X, kn, a


def season(T, h):
    """What happened h seasons later, cut down to these players' even-strength attack and defense, levels by position left open."""
    D = V.load(root); s = V.cross(D, T + h); ids = s['ids']; n = len(ids); m = 4 * n; N = s['N']; x = slice(m, None); E = np.linalg.pinv(N[x, x]); M = N[:m, :m] - N[:m, x] @ E @ N[x, :m]; v = s['v']['flurry'][:m] - N[:m, x] @ E @ s['v']['flurry'][x]
    X, kn, a = features(T, ids); e = slice(0, 2 * n); v = v[e] - M[e, 2 * n:] @ np.r_[a.po.fillna(0), a.pd.fillna(0)] * (.958, .895, .837, .8, .778)[h - 1]
    sg = np.r_[np.ones(n), -np.ones(n)]; N = M[e, e] * sg[:, None] * sg; v = v * sg; F = X['F'] == 1; L = np.zeros((2 * n, 8))          # both sides: positive is good
    for i, q in enumerate((kn & F, kn & ~F, ~kn & F, ~kn & ~F)):
        L[:n, i] = q; L[n:, i + 4] = q
    B = N @ L; P = np.linalg.pinv(L.T @ B); return dict(N=N - B @ P @ B.T, v=v - B @ P @ (L.T @ v), X=X, kn=kn, n=n, Z=np.column_stack([X[q] for q in KEYS]))


def simple(D):
    X, kn, n = D['X'], D['kn'], D['n']; c = X['age'] * kn; F = X['F']; C = np.column_stack([c * F, c * (1 - F), c * c * F, c * c * (1 - F)]); Q = np.zeros((2 * n, 9)); Q[:n, 0], Q[n:, 0] = X['o'], X['d']; Q[:n, 1:5] = C; Q[n:, 5:] = C; return Q


def learn(S):
    """Trees added one at a time, each on what is still missed."""
    Q = [simple(D) for D in S]; g = np.linalg.solve(sum(q.T @ D['N'] @ q for q, D in zip(Q, S)), sum(q.T @ D['v'] for q, D in zip(Q, S))); P = [q @ g for q in Q]; trees = []
    for _ in range(TREES):
        for s in (0, 1):
            xs, ys, ws = [], [], []
            for D, p in zip(S, P):
                e = slice(s * D['n'], (s + 1) * D['n']); H = np.diag(D['N'])[e]; m = D['kn'] & (H > 1e-6); xs.append(D['Z'][m]); ys.append((D['v'] - D['N'] @ p)[e][m] / H[m]); ws.append(H[m])
            t = DecisionTreeRegressor(max_depth=3, min_weight_fraction_leaf=.04, random_state=0).fit(np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)); trees.append((s, t))
            for D, p in zip(S, P):
                p[s * D['n']:(s + 1) * D['n']] += STEP * t.predict(D['Z']) * D['kn']
    return g, trees


def adjust(trees, Z, kn):
    a = np.zeros((2, len(Z)))
    for s, t in trees:
        a[s] += STEP * t.predict(Z) * kn
    return a


SMOOTH = (lambda X: X @ np.linalg.pinv(X))(np.column_stack([np.ones(5), np.arange(5) - 2.]))          # a straight line through the five years, so one player's years do not zigzag


def job(h):
    S = {T: season(T, h) for T in range(2012, NOW - h)}; r = {}
    for Y in range(2019, NOW):
        past = [S[T] for T in S if T + h < Y]; r[Y] = learn(past if past else [S[2012]])
    return r, learn(list(S.values()))[1]


def score(a):
    (h, Y), g, trees = a; D = season(Y - h, h); p = simple(D) @ g; A_ = np.array([adjust(t, D['Z'], D['kn']).ravel() for t in trees]); sc = lambda q: 2 * q @ D['v'] - q @ D['N'] @ q; return h, Y, sc(p), sc(p + A_[h - 1]), sc(p + SMOOTH[h - 1] @ A_)


if __name__ == '__main__':
    if mode == 'live':
        rating(NOW); [rating(T) for T in (NOW - 1, NOW - 2) if not (OUT / f'_path_{T}.parquet').exists()]
        ids = pd.read_parquet(OUT / f'_path_{NOW}.parquet').index; X, kn, _ = features(NOW, ids); Z = np.column_stack([X[k] for k in KEYS]); o = {}
        a = np.array([adjust(t, Z, kn) for _, t in sorted(pickle.load(open(OUT / '_trajectory.pkl', 'rb')).items())]); a = np.tensordot(SMOOTH, a, 1)
        for h in range(1, 6):
            o[f'off{h}'], o[f'def{h}'] = a[h - 1]
        o = pd.DataFrame(o, index=pd.Index(ids, name='playerId')); o.to_csv(OUT / '_trajectory.csv'); print(o.describe().loc[['std', 'min', 'max']].round(3).to_string())
    else:
        with cf.ProcessPoolExecutor(6) as ex:
            list(ex.map(rating, range(2010, NOW)))
        with cf.ProcessPoolExecutor(4) as ex:
            R = list(ex.map(job, range(1, 6)))
        with cf.ProcessPoolExecutor(6) as ex:
            d = list(ex.map(score, [((h, Y), R[h - 1][0][Y][0], [R[k][0][Y][1] for k in range(5)]) for h in range(1, 6) for Y in range(max(2019, 2016 + h), NOW)]))
        d = pd.DataFrame(d, columns=['h', 'Y', 'simple', 'path', 'smooth']); g = d.groupby('h')[['simple', 'path', 'smooth']].sum(); w = lambda k: (d[k] > d.simple).groupby(d.h).sum()
        print(pd.DataFrame({'path, simple = 100': (100 * g.path / g.simple).round(1), 'better in': w('path'), 'smoothed': (100 * g.smooth / g.simple).round(1), 'better in ': w('smooth'), 'of': d.groupby('h').size()}).to_string()); pickle.dump({h: r[1] for h, r in zip(range(1, 6), R)}, open(OUT / '_trajectory.pkl', 'wb'))
