"""Do height and weight matter for different kinds of skaters? Styles come from what players do on the ice, never from size or Value.
1. Value by size within each style. 2. Does size say anything about later play that the rating misses, one and three years on?
Height and weight are the latest listed, not the ones at the time. Usage: test_size.py <project>"""
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V, aging as A
FEAT = ['tries', 'close', 'goals', 'first', 'hits', 'blocks', 'take', 'give', 'pen', 'pp', 'pk', 'own', 'draws']; KF, KD = 4, 3


def features(D):
    s = D['skaters']; a = s[s.situation == 'all'].set_index(['playerId', 'season']); a = a[~a.index.duplicated()]; t = lambda k: s[s.situation == k].drop_duplicates(['playerId', 'season']).set_index(['playerId', 'season']).icetime.reindex(a.index).fillna(0)
    r = pd.DataFrame({'t': a.icetime, 'x': a.I_F_xGoals, 'n': a.I_F_unblockedShotAttempts, 'tries': a.I_F_shotAttempts, 'goals': a.I_F_goals, 'first': a.I_F_primaryAssists, 'hits': a.I_F_hits, 'blocks': a.shotsBlockedByPlayer, 'take': a.I_F_takeaways, 'give': a.I_F_giveaways, 'pen': a.penalties, 'pp': t('5on4'), 'pk': t('4on5'), 'own': a.I_F_dZoneShiftStarts, 'off': a.I_F_oZoneShiftStarts, 'draws': a.faceoffsWon + a.faceoffsLost})
    p = r.copy(); p.index = p.index.set_levels(p.index.levels[1] + 1, level=1); r = r.add(p.reindex(r.index).fillna(0) * .5)          # this season and half of the last
    f = pd.DataFrame({k: r[k] / r.t * 3600 for k in ('tries', 'goals', 'first', 'hits', 'blocks', 'take', 'give', 'pen', 'draws')}); f['pp'] = r.pp / r.t; f['pk'] = r.pk / r.t; f['close'] = r.x / r.n.clip(lower=1); f['own'] = r.own / (r.own + r.off).clip(lower=1); f = f[r.t > 60 * 400].copy(); f['F'] = a.position.reindex(f.index) != 'D'; f['name'] = a['name'].reindex(f.index)
    f[FEAT] = f.groupby([f.F.values, f.index.get_level_values(1)])[FEAT].transform(lambda v: (v - v.mean()) / v.std()).clip(-3, 3); return f


def kmeans(X, k):
    best = None
    for seed in range(20):
        g = np.random.default_rng(seed); c = X[g.choice(len(X), k, replace=False)]
        for _ in range(100):
            l = ((X[:, None] - c) ** 2).sum(2).argmin(1); n = np.array([X[l == i].mean(0) if (l == i).any() else X[g.integers(len(X))] for i in range(k)])
            if np.allclose(n, c): break
            c = n
        e = ((X - c[l]) ** 2).sum()
        if best is None or e < best[0]: best = (e, l, c)
    return best[1:]


def size(f):
    b = pd.read_parquet(root / 'data/clean/bios.parquet').drop_duplicates('playerId').set_index('playerId').reindex(f.index.get_level_values(0)); f['cm'], f['kg'] = b.h.values, b.w.values; f = f[f.cm.notna() & f.kg.notna()].copy()
    for F in (True, False):
        m = (f.F == F).values; h, w = f.cm[m], f.kg[m]; k = np.polyfit(h, w, 1); f.loc[m, 'tall'] = (h - h.mean()) / 5; f.loc[m, 'heavy'] = (w - np.polyval(k, h)) / 5          # per 5 cm, and per 5 kg more than usual for the height
    return f


def one(T):
    D = V.load(root); f = V.fit(D, T); D.pop('_cross'); L = pd.read_parquet(root / 'data/clean/_styles.parquet').xs(T, level=1); out = {}
    for h in (1, 3):
        if T + h > 2025: break
        s = V.cross(D, T + h); D.pop('_cross'); ids = s['ids']; n = len(ids); m = 4 * n; q = L.reindex(ids); st = q['style'].fillna(-1).values; a = np.nan_to_num(A.ages(ids, T).values, nan=27); C = [V.vector(f, ids)]; F = f.F.reindex(ids).fillna(True).values.astype(bool); ok = st >= 0
        def add(v):
            for lo, sg in ((0, 1), (n, -1)): z = np.zeros(m); z[lo:lo + n] = sg * np.nan_to_num(v); C.append(z)                      # attack, defense; positive is good
        for g in range(KF + KD): add(st == g)
        add(~ok & F); add(~ok & ~F); add((ok & F) * (a - 27)); add((ok & ~F) * (a - 27))
        for g in range(KF + KD): add(q.tall.values * (st == g)); add(q.heavy.values * (st == g))
        for p in (F, ~F): add(q.tall.values * ok * p * (a >= 28)); add(q.heavy.values * ok * p * (a >= 28))
        Q = np.column_stack(C); x = slice(m, None); N = s['N']; E = np.linalg.pinv(N[x, x]); c = N[x, :m] @ Q; v = s['v']['flurry']; out[h, T + h] = (Q.T @ N[:m, :m] @ Q - c.T @ E @ c, Q.T @ v[:m] - c.T @ E @ v[x])
    return out


def solve(R, cols):
    N = sum(r[0] for r in R)[np.ix_(cols, cols)]; return np.linalg.solve(N + 1e-9 * np.trace(N) * np.eye(len(cols)), sum(r[1] for r in R)[cols])


if __name__ == '__main__':
    f = size(features(V.load(root))); f['style'] = -1
    for F, k, add in ((True, KF, 0), (False, KD, KF)):
        m = (f.F == F).values; l, c = kmeans(f.loc[m, FEAT].values, k); f.loc[m, 'style'] = l + add; print(pd.DataFrame(c, columns=FEAT, index=range(add, add + k)).round(1).to_string())
    f[['style', 'tall', 'heavy', 'cm', 'kg']].to_parquet(root / 'data/clean/_styles.parquet')
    H = pd.read_parquet(root / 'data/clean/value_history.parquet').drop_duplicates(['playerId', 'season']).set_index(['playerId', 'season']); f['value'] = H.value.reindex(f.index); f['gp'] = H.gp.reindex(f.index)
    f['age'] = pd.concat([pd.Series(A.ages(g.index.get_level_values(0), y).values, g.index) for y, g in f.groupby(level=1)]).reindex(f.index)
    rng = np.random.default_rng(0); rows = []
    for g, q in f[f.value.notna() & f.age.notna()].groupby('style'):
        X = np.c_[q.tall, q.heavy, q.age - 27, (q.age - 27) ** 2, np.ones(len(q))]; y = q.value.values; b = np.linalg.lstsq(X, y, rcond=None)[0]; ix = list(q.reset_index(drop=True).groupby(q.index.get_level_values(0)).indices.values()); B = []
        for _ in range(300): k = np.concatenate([ix[i] for i in rng.integers(0, len(ix), len(ix))]); B.append(np.linalg.lstsq(X[k], y[k], rcond=None)[0][:2])
        lo, hi = np.quantile(B, [.025, .975], axis=0); now = q[q.index.get_level_values(1) == 2026].nlargest(5, 'value').name.tolist(); rows.append({'style': g, 'seasons': len(q), 'players': len(ix), 'cm': q.cm.mean(), 'kg': q.kg.mean(), 'value': y.mean(), 'per 5cm': b[0], 'lo': lo[0], 'hi': hi[0], 'per 5kg': b[1], 'lo ': lo[1], 'hi ': hi[1], 'best now': now})
    print('1. VALUE BY SIZE'); print(pd.DataFrame(rows).round(1).to_string(index=False)); R = {}
    with cf.ProcessPoolExecutor(5) as ex:
        for o in ex.map(one, range(2024, 2010, -1)): R |= o
    G = KF + KD; base = list(range(1 + 2 * G + 8)); n0 = len(base); full = list(range(n0 + 4 * G + 8)); sz = base + list(range(n0, n0 + 4 * G)); print('2. SIZE BEYOND THE RATING, goals per 82 games per step (17 h forwards, 24 h defense), t from leaving out seasons')
    for h in (1, 3):
        ks = [k for k in R if k[0] == h]; b = solve([R[k] for k in ks], full); J = np.array([solve([R[k] for k in ks if k != o], full) for o in ks]); se = np.sqrt((len(ks) - 1) / len(ks) * ((J - J.mean(0)) ** 2).sum(0)); lab = [f'{g} {w} {s}' for g in range(G) for w in ('tall', 'heavy') for s in ('attack', 'defense')] + [f'{p} 28+ {w} {s}' for p in 'FD' for w in ('tall', 'heavy') for s in ('attack', 'defense')]; hrs = np.array([17 if g < KF else 24 for g in range(G) for _ in range(4)] + [17] * 4 + [24] * 4)
        t = pd.DataFrame({'effect': b[n0:] * hrs, 't': b[n0:] / se[n0:]}, index=lab); print(h, 'years on'); print(t[t.t.abs() > 2].round(2).to_string()); gains = []
        for k in ks:
            tr = [R[j] for j in ks if j[1] < k[1]]
            if len(tr) < 4: continue
            m = {}
            for nm, c in (('base', base), ('size', sz), ('size+age', full)): w = solve(tr, c); N, v = R[k]; m[nm] = 2 * w @ v[c] - w @ N[np.ix_(c, c)] @ w          # squared error removed
            gains.append({'season': k[1], 'size': 100 * (m['size'] / m['base'] - 1), 'size+age': 100 * (m['size+age'] / m['base'] - 1)})
        print('gain in what is explained on later seasons, %'); print(pd.DataFrame(gains).sort_values('season').round(2).to_string(index=False))
