"""Models that go beyond adding players up, on the bench in onice_lab.py (run its build and linear steps first).
Usage: onice_lab2.py <project> <work folder> <mode> <T,T,..>
pairs     chemistry: each pair or forward line that has played together gets its own effect
factors   hidden traits: every player gets a few learned traits; how teammates' and opponents' traits combine adds to the rate
table     one row per stretch with ratings known beforehand, for the next two
learned   boosted trees and a neural net on the whole line-up, trained on the seasons before
matchup   does good defense take away more from good attackers?"""
import sys, time
from pathlib import Path
root, work = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd, scipy.sparse as sp
import value as V, onice_lab as L
from onice_lab import NB, NC, DECAY


def people(X, n):
    """Attackers and defenders of each row as column numbers, -1 where fewer than six."""
    out = []
    for lo in (0, n):
        Q = X[:, lo:lo + n].tocsr(); Q.sort_indices(); c = np.diff(Q.indptr); a = np.full((Q.shape[0], 6), -1, np.int32); r = np.repeat(np.arange(Q.shape[0]), c); a[r, np.arange(len(r)) - Q.indptr[r]] = Q.indices; out.append(a)
    return out


class Past:
    """All stretches of seasons T-5 to T, in one numbering of the players."""
    def __init__(s, T, back=4):
        s.T = T; yrs = [y for y in range(T - 1 - back, T + 1) if y >= 2009]; s.S = {y: dict(np.load(work / f'S_{y}.npz')) for y in yrs}; every = [np.load(work / f'S_{y}.npz')['ids'] for y in range(max(T - 1 - L.BACK, 2009), T + 1)]
        s.ids = np.unique(np.concatenate(every)); s.n = len(s.ids); A, B, s.X = [], [], {}
        for y in yrs:
            X = sp.load_npz(work / f'X_{y}.npz'); q = s.S[y]; j = np.r_[np.searchsorted(s.ids, q['ids']), -1]; a, b = people(X, len(q['ids'])); A.append(j[a]); B.append(j[b]); s.X[y] = X
        s.A, s.B = np.concatenate(A), np.concatenate(B); c = lambda k: np.concatenate([s.S[y][k] for y in yrs]); s.w, s.y, s.b = c('w'), c('flurry'), c('b'); s.yr = np.concatenate([np.full(len(s.S[y]['w']), y) for y in yrs]); s.now = s.yr == T
        s.cols = {y: np.r_[(j := np.searchsorted(s.ids, s.S[y]['ids'])), j + s.n, 2 * s.n + np.arange(NC)] for y in yrs}
    def base(s, k):
        be = np.load(work / f'beta_{s.T}_{k}.npy'); return np.concatenate([s.X[y] @ be[s.cols[y]] for y in s.S])
    def weight(s, k):
        d = np.array([DECAY.get(b, 0) for b in range(9)])[np.maximum(s.T - s.yr - (k == 0), 0)]; return d * (~s.now | (s.b < k))


def bench(D, T):
    s = L.Bench.__new__(L.Bench); s.T = T; t = dict(np.load(work / f'S_{T}.npz')); s.S = {T: t}; s.w, s.g, s.b = t['w'], t['g'], t['b']; s.sg = np.where(t['home'] == 1, 1, -1); s.out = {}; s.row = {}; return s


def finish(s, kind):
    d, mse = s.frame(); d.to_parquet(work / f'{kind}_{s.T}.parquet'); pd.Series(mse).to_json(work / f'{kind}_{s.T}.json')


def cg(Z, w, r, lam, it=40):
    """Ridge: least squares of r (sum over each unit, not rate) on Z with unit time w."""
    b = Z.T @ r; d = 1 / (Z.multiply(w[:, None]).T.multiply(Z.T).sum(1).A1 + lam) if hasattr(sp.csr_matrix((1, 1)).sum(1), 'A1') else 1 / (np.asarray(Z.T @ w).ravel() + lam)
    x = np.zeros(Z.shape[1]); q = b.copy(); z = d * q; p = z.copy(); rz = q @ z
    for _ in range(it):
        Ap = Z.T @ (w * (Z @ p)) + lam * p; a = rz / (p @ Ap); x += a * p; q -= a * Ap; z = d * q; n = q @ z
        if n < 1e-10 * (b @ (d * b)): break
        p = z + n / rz * p; rz = n
    return x


def units(Q, n, F):
    """Distinct groups of players, and the pairs and forward lines inside each."""
    s = np.sort(Q, 1); u, inv = np.unique(s, axis=0, return_inverse=True); inv = inv.ravel(); f = np.r_[F, False]; R, K, kind = [], [], []
    for i in range(6):
        for j in range(i + 1, 6):
            ok = np.nonzero(u[:, i] >= 0)[0]; a, b = u[ok, i].astype(np.int64), u[ok, j].astype(np.int64); R.append(ok); K.append(a * n + b); kind.append(f[a].astype(int) + f[b])                     # 0 two defensemen, 1 mixed, 2 two forwards
    fw = np.where((u >= 0) & f[u], u, n + 5); fw.sort(1); ok = np.nonzero((fw[:, 2] < n) & (fw[:, 3] > n))[0]; R.append(ok); K.append((fw[ok, 0].astype(np.int64) * n + fw[ok, 1]) * n + fw[ok, 2] + 10 ** 12); kind.append(np.full(len(ok), 3))
    return inv, len(u), np.concatenate(R), np.concatenate(K), np.concatenate(kind)


def pairs(T):
    t0 = time.time(); D = V.load(root); s = bench(D, T); p = Past(T); n = p.n; F = D['skaters'].groupby('playerId').F.last().reindex(p.ids).fillna(True).values.astype(bool); sides = []
    for Q in (p.A, p.B):
        inv, m, R, K, kind = units(Q, n, F); keys, col = np.unique(K, return_inverse=True); kd = np.zeros(len(keys), int); kd[col] = kind; sides.append((inv, m, sp.csr_matrix((np.ones(len(R), np.float32), (R, col)), (m, len(keys))), kd))
    for k in range(NB):
        base = p.base(k); W = p.weight(k) * p.w; res = p.weight(k) * p.y - W * base; s.save('today', k, base[p.now]); add = {}
        for inv, m, Z, kd in sides:
            uw, ur = np.bincount(inv, W, m), np.bincount(inv, res, m); on = uw > 0; time_ = Z.T @ uw
            for nm, kinds, lam in [(f'all pairs, {l}', (0, 1, 2), l) for l in (30, 100, 300)] + [('forward pairs, 100', (2,), 100), ('defense pairs, 100', (0,), 100), ('forward lines, 100', (3,), 100), ('pairs and lines, 100', (0, 1, 2, 3), 100)]:
                c = np.isin(kd, kinds) & (time_ > .5); g = cg(Z[on][:, c], uw[on], ur[on], lam); e = np.zeros(len(kd)); e[c] = g; add[nm] = add.get(nm, 0) + (Z @ e)[inv[p.now]]
        for nm, a in add.items(): s.save(nm, k, base[p.now] + a)
    finish(s, 'pairs'); return T, round(time.time() - t0)


def factors(T, rank=6):
    """Traits fitted by L-BFGS on what the regression leaves over. Refitted at the start and the middle of the season."""
    from scipy.optimize import minimize
    t0 = time.time(); D = V.load(root); s = bench(D, T); p = Past(T, 2); n = p.n; m = len(p.w); one = lambda Q: sp.csr_matrix((np.ones((Q >= 0).sum(), np.float32), (np.nonzero(Q >= 0)[0], Q[Q >= 0])), (m, n)); XA, XB = one(p.A), one(p.B); start = {}
    def parts(U): a, b, c, d = U; return XA @ a, XB @ b, XA @ c, XB @ d
    def value(U, X=None):
        sa, sb, sc, sd = parts(U); return .5 * ((sa ** 2).sum(1) - XA @ (U[0] ** 2).sum(1)) + .5 * ((sb ** 2).sum(1) - XB @ (U[1] ** 2).sum(1)) + (sc * sd).sum(1)
    for k in range(NB):
        base = p.base(k); s.save('today', k, base[p.now])
        for lam in (14., 20.):
            if k in (0, 3):
                W = (p.weight(k) * p.w).astype(np.float32); r = np.where(p.w > 0, p.y / p.w - base, 0).astype(np.float32)
                keep = W > 0; Xa, Xb, Wk, rk = XA[keep], XB[keep], W[keep], r[keep]; Xat, Xbt = Xa.T.tocsr(), Xb.T.tocsr()
                def loss(x):
                    U = x.reshape(4, n, rank).astype(np.float32); sa, sb, sc, sd = Xa @ U[0], Xb @ U[1], Xa @ U[2], Xb @ U[3]
                    f = .5 * ((sa ** 2).sum(1) - Xa @ (U[0] ** 2).sum(1)) + .5 * ((sb ** 2).sum(1) - Xb @ (U[1] ** 2).sum(1)) + (sc * sd).sum(1); e = f - rk; we = Wk * e; G = np.empty_like(U)
                    G[0] = Xat @ (we[:, None] * sa) - (Xat @ we)[:, None] * U[0]; G[1] = Xbt @ (we[:, None] * sb) - (Xbt @ we)[:, None] * U[1]; G[2] = Xat @ (we[:, None] * sd); G[3] = Xbt @ (we[:, None] * sc)
                    return float((we.astype(float) @ e) / 2 + lam / 2 * (x ** 2).sum()), (G.astype(float).ravel() + lam * x)
                x0 = start.get(lam, np.random.default_rng(1).normal(0, .15, 4 * n * rank)); start[lam] = minimize(loss, x0, jac=True, method='L-BFGS-B', options=dict(maxiter=30)).x
            U = start[lam].reshape(4, n, rank); i = p.now; s.save(f'traits, {lam:g}', k, base[i] + value(U)[i]); a = U[2:]; s.save(f'traits, opponents only, {lam:g}', k, base[i] + ((XA @ a[0]) * (XB @ a[1])).sum(1)[i])
    finish(s, 'factors'); return T, round(time.time() - t0), float(np.abs(start[14.]).mean())


def table(T):
    """Line-ups as numbers known before the block: each player's offense and defense, best first, own shooting and passing, time together, score and fatigue."""
    D = V.load(root); p = Past(T); n = p.n; sk = D['skaters']; F = sk.groupby('playerId').F.last().reindex(p.ids).fillna(True).values.astype(bool); f = V.features(D, T - 1, p.ids)[1]; st = np.nan_to_num(np.c_[f['ev'], np.column_stack([f['extra'][k] for k in ('hits', 'blocks', 'takeaways', 'giveaways')])])
    i = p.now; A, B = p.A[i], p.B[i]; b = p.b[i]; m = i.sum(); out = np.zeros((m, 0)); X = p.X[T]; nn = len(p.S[T]['ids']); C = X[:, 2 * nn:].toarray(); keep = np.setdiff1d(np.arange(NC), np.r_[L.OFF, 3:9]); base = np.zeros(m); P = {}
    key = lambda Q: np.stack([np.where((Q[:, x] >= 0) & (Q[:, y] >= 0), np.minimum(Q[:, x], Q[:, y]).astype(np.int64) * n + np.maximum(Q[:, x], Q[:, y]), -1) for x in range(5) for y in range(x + 1, 5)], 1)
    pair = {}
    for nm, Q in (('A', p.A), ('B', p.B)):
        kk = key(Q); pair[nm] = np.unique(kk, return_inverse=True); pair[nm] = (pair[nm][0], pair[nm][1].reshape(kk.shape))
    cols = {}
    for k in range(NB):
        q = b == k; be = np.load(work / f'beta_{T}_{k}.npy'); base[q] = p.base(k)[i][q]; W = p.weight(k) * p.w
        for nm, Q in (('A', A), ('B', B)):
            Qk = Q[q]; g = np.r_[F, False][Qk] & (Qk >= 0); d = ~g & (Qk >= 0)
            for rn, r in (('off', be[:n]), ('def', -be[n:2 * n])):
                z = np.r_[r, 0][Qk]
                for pos, on, c in (('F', g, 3), ('D', d, 2)):
                    t = np.sort(np.where(on, z, -9), 1)[:, ::-1][:, :c]; t = np.where(t < -8, np.nan, t)
                    for j in range(c): cols.setdefault(f'{nm} {rn} {pos}{j}', np.full(m, np.nan))[q] = t[:, j]
            for j in range(st.shape[1]): cols.setdefault(f'{nm} style {j}', np.zeros(m))[q] = np.r_[st[:, j], 0][Qk].sum(1)
            u, inv = pair[nm]; h = np.bincount(inv.ravel(), np.repeat(W, inv.shape[1]), len(u)); h[u < 0] = np.nan; t = h[inv[i][q]]
            cols.setdefault(f'{nm} together mean', np.zeros(m))[q] = np.nanmean(np.log1p(t), 1); cols.setdefault(f'{nm} together min', np.zeros(m))[q] = np.nanmin(np.log1p(t), 1)
            cols.setdefault(f'{nm} forwards', np.zeros(m))[q] = g.sum(1); cols.setdefault(f'{nm} defense', np.zeros(m))[q] = d.sum(1)
        cols.setdefault('controls', np.zeros(m))[q] = C[q] @ be[2 * n:]
    for j in keep: cols[f'c{j}'] = C[:, j]
    d = pd.DataFrame(cols).astype(np.float32); d['base'] = base; d['y'] = p.y[i] / p.w[i]; d['w'] = p.w[i]; d['b'] = b; d['g'] = p.S[T]['g']; d['home'] = p.S[T]['home']; d.to_parquet(work / f'table_{T}.parquet'); return T, d.shape


def learned(T):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    from sklearn.neural_network import MLPRegressor
    t0 = time.time(); tr = pd.concat([pd.read_parquet(work / f'table_{y}.parquet') for y in range(max(T - 5, 2012), T)]); te = pd.read_parquet(work / f'table_{T}.parquet'); s = bench(None, T); fc = [c for c in tr.columns if c not in ('y', 'w', 'b', 'g', 'home')]; r = (tr.y - tr.base).values; P = {'today': te.base.values}
    rate = [c for c in fc if ' off ' in c or ' def ' in c or c in ('base', 'controls') or 'forwards' in c or c.endswith('defense')]
    for nm, cc in (('boosted trees, ratings', rate), ('boosted trees, everything', fc)):
        P[nm] = te.base.values + np.mean([H(learning_rate=.03, max_iter=120, max_leaf_nodes=8, min_samples_leaf=4000, l2_regularization=50, max_features=.4, early_stopping=False, random_state=z).fit(tr[cc], r, sample_weight=tr.w).predict(te[cc]) for z in (0, 1)], 0)
    # neural net: short stretches are noisy, so stretches are drawn by length instead of weighted
    mu, sd = tr[fc].mean(), tr[fc].std() + 1e-6; Xt, Xe = (((q[fc] - mu) / sd).fillna(0).clip(-5, 5).values.astype(np.float32) for q in (tr, te)); rng = np.random.default_rng(0); pr = tr.w.values / tr.w.sum(); sc = r.std(); o = []
    for z in range(3):
        j = rng.choice(len(tr), 700000, p=pr); o.append(MLPRegressor(hidden_layer_sizes=(48, 16), alpha=30., batch_size=4096, learning_rate_init=.001, max_iter=6, random_state=z).fit(Xt[j], np.clip(r[j], -40, 40) / sc).predict(Xe) * sc)
    P['neural net'] = te.base.values + np.mean(o, 0); P['trees and net'] = (P['boosted trees, everything'] + P['neural net']) / 2
    for nm, v in P.items():
        for k in range(NB): s.save(nm, k, v)
    finish(s, 'learned'); return T, round(time.time() - t0)


def matchup(T):
    """Sums for one pooled regression: rate = base pieces + interaction of the attack with the defending forwards and defensemen."""
    d = pd.read_parquet(work / f'table_{T}.parquet'); f = lambda s, r, q: d[[c for c in d if c.startswith(f'{s} {r} {q}')]].fillna(0).sum(axis=1).values; full = (d['A forwards'] == 3) & (d['B forwards'] == 3) & (d['A defense'] == 2) & (d['B defense'] == 2); w = d.w.values * full
    c = lambda v: v - np.average(v, weights=w); O, DF, DD, OF = c(f('A', 'off', 'F') + f('A', 'off', 'D')), c(f('B', 'def', 'F')), c(f('B', 'def', 'D')), c(f('A', 'off', 'F')); X = np.c_[np.ones(len(d)), d.controls, O, DF, DD, O * DF, O * DD, O * O]; e = (d.y.values)
    s = bench(None, T); base = d.base.values; s.save('today', 0, base, False); m = np.average(base, weights=d.w); ct = d.controls.values; A, B = base - ct, None; o = f('A', 'off', 'F') + f('A', 'off', 'D'); dd = o - A
    P = {'today': base, 'multiplies instead of adds': np.maximum(ct, .3) * np.maximum(1 + o / m, .1) * np.maximum(1 - dd / m, .1)}; s.out = {}
    for nm, v in P.items():
        for k in range(NB): s.save(nm, k, v)
    finish(s, 'matchup'); wt = lambda v: np.sqrt(np.average(c(v) ** 2, weights=w)); return dict(T=T, X=X.astype(np.float32), w=w, y=e, g=d.g.values + T * 10000, sd=[wt(O), wt(DF), wt(DD)])


def match_report(R):
    for lab, Q in (('to 2018', [r for r in R if r['T'] <= 2018]), ('2019-26', [r for r in R if r['T'] > 2018]), ('all', R)):
        if not Q: continue
        X, w, y, g = (np.concatenate([r[k] for r in Q]).astype(float) for k in ('X', 'w', 'y', 'g')); I = np.linalg.inv(X.T @ (X * w[:, None])); b = I @ (X.T @ (w * y)); e = (y - X @ b) * w; u, j = np.unique(g, return_inverse=True); S = np.stack([np.bincount(j, X[:, q] * e) for q in range(X.shape[1])], 1); se = np.sqrt(np.diag(I @ (S.T @ S) @ I)); sd = np.mean([r['sd'] for r in Q], 0)
        print(lab, 'hours', round(w.sum())); print(pd.DataFrame({'b': b, 'se': se, 't': b / se}, index=['one', 'controls', 'attack', 'defending forwards', 'defensemen', 'attack x defending forwards', 'attack x defensemen', 'attack squared']).round(3).to_string()); print('one sd of attack, defending forwards, defensemen (xG per 60)', sd.round(3))


if __name__ == '__main__':
    mode = sys.argv[3]; t0 = time.time(); Ts = list(map(int, sys.argv[4].split(','))); R = []
    with cf.ProcessPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 4) as ex:
        for o in ex.map(globals()[mode], Ts):
            R.append(o)
            if mode != 'matchup': print(o, flush=True)
    if mode == 'matchup': match_report(R)
    if mode != 'table': L.report(mode)
    print('seconds', round(time.time() - t0))
