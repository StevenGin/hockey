"""Can anything beat the regression for sharing credit among everyone on the ice? Even strength only.
Each season is cut into six blocks of games. Every model sees only the games before a block and predicts that block:
expected goals of each stretch, added up to home minus away for each game. Usage: onice_lab.py <project> <work folder>
build                 cut the seasons up (once)
linear <T,T,..>       today's regression, other shrinkage, heavier tails, other targets
drifting <T,..> <a:b> ratings that drift over time; a = how much of a rating is left a season later, b = shrinkage. Needs linear
fade <T,T,..>         how fast older seasons should count for less. Needs linear
report <mode>         results so far"""
import sys, time
from pathlib import Path
root, work = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, lapack
import model as M, value as V

NB, NC, BACK = 6, V.NC, 4
OFF = np.r_[V.BEFORE, V.REST]                                      # controls the live model leaves out
TG = ('flurry', 'goals')
DECAY = V.P['decay']


def build(Y):
    D = {'root': str(root)}; r = V.rows(D, Y); ev = r['st'] <= 2; n = len(r['ids']); X = r['X'][ev]
    X = sp.hstack([X[:, :2 * n], X[:, 4 * n:]]).tocsr().astype(np.float32); w = r['w'][ev]; g = r['game'][ev]; b = (g * NB // (g.max() + 1)).astype(np.int8)
    N, v = [], []
    for k in range(NB):
        q = b == k; Q = X[q]; N.append((Q.T @ Q.multiply(w[q][:, None]).tocsr()).toarray().astype(np.float32)); v.append([Q.T @ r['V'][t][ev][q] for t in TG])
    sp.save_npz(work / f'X_{Y}.npz', X, compressed=False); np.savez(work / f'S_{Y}.npz', N=np.array(N), v=np.array(v), w=w, g=g, b=b, home=r['home'][ev], ids=r['ids'], **{t: r['V'][t][ev] for t in TG})
    return Y, X.shape, X.nnz


class Bench:
    """Everything needed to predict season T from the past."""
    def __init__(s, D, T):
        s.T = T; s.S = {y: dict(np.load(work / f'S_{y}.npz')) for y in range(max(T - 1 - BACK, 2009), T + 1)}
        s.ids = np.unique(np.concatenate([q['ids'] for q in s.S.values()])); s.n = n = len(s.ids)
        s.F, f = V.features(D, T - 1, s.ids); more = np.column_stack([f['extra'][k] for k in V.P['extra']]); F = s.F
        def prior(z):
            return np.column_stack([np.where(F, -.5, .5), z * F[:, None], z * ~F[:, None], more * F[:, None], more * ~F[:, None]])
        Z = np.nan_to_num(prior(f['ev'])); Zd = np.nan_to_num(prior(f['ev'][:, [0]])); s.Z = sp.block_diag([Z, Zd]).toarray(); s.nb = s.Z.shape[1]
        s.ix = {y: np.r_[(j := np.searchsorted(s.ids, q['ids'])), j + n, 2 * n + np.arange(NC)] for y, q in s.S.items()}
        s.X = sp.load_npz(work / f'X_{T}.npz'); t = s.S[T]; s.w, s.g, s.b = t['w'], t['g'], t['b']; s.sg = np.where(t['home'] == 1, 1, -1); s.out = {}; s.row = {}

    def turn(s, N, v):
        """From ratings to deviations from what usage and own shots say."""
        m = 2 * s.n; Z = s.Z; N = N.copy(); off = m + OFF; N[off] = 0; N[:, off] = 0; v = v.copy(); v[off] = 0
        a = N[:, :m] @ Z; K = m + s.nb + NC; A = np.empty((K, K)); p, q, c = slice(0, m), slice(m, m + s.nb), slice(m + s.nb, K)
        A[p, p] = N[:m, :m]; A[p, q] = a[:m]; A[q, p] = a[:m].T; A[q, q] = Z.T @ a[:m]; A[c, q] = a[m:]; A[q, c] = a[m:].T; A[p, c] = N[:m, m:]; A[c, p] = N[m:, :m]; A[c, c] = N[m:, m:]
        return A, np.concatenate([v[:m], Z.T @ v[:m], v[m:]])

    def beta(s, sol):
        m = 2 * s.n; return np.r_[sol[:m] + s.Z @ sol[m:m + s.nb], sol[m + s.nb:]]

    def one(s, y, k):
        q = s.S[y]; K = 2 * s.n + NC; N = np.zeros((K, K)); v = np.zeros((K, len(TG))); ix = s.ix[y]; N[np.ix_(ix, ix)] = q['N'][k]; v[ix] = q['v'][k].T; return N, v

    def put(s, name, k, beta, only_now=True):
        """Predict block k (or, before the season, every block)."""
        rate = s.X @ beta[s.ix[s.T]]; s.save(name, k, rate, only_now)

    def save(s, name, k, rate, only_now=True):
        q = s.b == k if only_now else np.ones(len(s.b), bool)
        s.out.setdefault(name, np.zeros(s.g.max() + 1)); s.out[name] += np.bincount(s.g[q], (rate * s.w * s.sg)[q], len(s.out[name]))
        if only_now: s.row.setdefault(name, np.zeros(len(s.b), np.float32))[q] = rate[q]

    def lam(s, ev=20., prior=200.):
        return np.r_[np.full(2 * s.n, ev), np.full(s.nb, prior), np.full(NC, .1)]

    def frame(s):
        t = s.S[s.T]; G = s.g.max() + 1; d = pd.DataFrame(s.out); d['xg'] = np.bincount(s.g, t['flurry'] * s.sg, G); d['goals'] = np.bincount(s.g, t['goals'] * s.sg, G); d['season'] = s.T; d['block'] = np.arange(G) * NB // G
        y = t['flurry'] / s.w; mse = {k: float(np.average((r - y) ** 2, weights=s.w)) for k, r in s.row.items()}; return d, mse


def solve(A, v, lam):
    A = A.copy(); A[np.diag_indices_from(A)] += lam; return cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), v, check_finite=False)


def inv(A):
    c, i = lapack.dpotrf(A, lower=1, overwrite_a=1); assert i == 0; c, i = lapack.dpotri(c, lower=1, overwrite_c=1); assert i == 0; return np.tril(c) + np.tril(c, -1).T


def static_sum(s, k, decay):
    """All games before block k of season T, older seasons counting less."""
    K = 2 * s.n + NC; N = np.zeros((K, K)); v = np.zeros((K, len(TG)))
    for y in s.S:
        back = s.T - y - (k == 0); q = s.S[y]; ks = range(NB) if y < s.T else range(k)
        if len(ks) and back in decay:
            ix = s.ix[y]; N[np.ix_(ix, ix)] += decay[back] * q['N'][list(ks)].sum(0, dtype=float); v[ix] += decay[back] * q['v'][list(ks)].sum(0).T
    return N, v


def drift(s, name, phi, ev=20.):
    """Ratings wander from game to game. phi: how much of a rating's distance from its starting estimate is still there a season later."""
    f = phi ** (1 / NB); m = 2 * s.n; l = s.lam(ev); P = np.diag(1 / l); th = np.zeros(len(l)); first = True
    for y in s.S:
        for k in range(NB):
            if not first:
                P[:m] *= f; P[:, :m] *= f; i = np.arange(m); P[i, i] += (1 - f * f) / ev; th[:m] *= f
                j = np.arange(m + s.nb, len(l)); P[j, j] += .002                         # score and fatigue effects may shift a little too
            first = False
            if y == s.T: s.put(name, k, s.beta(th))
            if y == s.T and k == 0: s.put(name + ' | whole season ahead', 0, s.beta(th), False)
            if y == s.T and k == NB - 1: return
            N, v = s.one(y, k); A, b = s.turn(N, v[:, 0]); I = inv(P); rhs = I @ th + b; P = inv(I + A); th = P @ rhs


def linear(T):
    t0 = time.time(); D = V.load(root); s = Bench(D, T); decays = {'': DECAY, 'faster fade': {0: 1., 1: .65, 2: .4, 3: .25, 4: .15}, 'slower fade': {0: 1., 1: .9, 2: .8, 3: .7, 4: .6}}
    for k in range(NB):
        for dn, dec in decays.items():
            N, v = static_sum(s, k, dec); A, b = s.turn(N, v[:, 0]); runs = {'today': (b, s.lam())} if not dn else {dn: (b, s.lam())}
            if not dn:
                bg = s.turn(N, v[:, 1])[1]; runs |= {'less shrinkage': (b, s.lam(12.)), 'more shrinkage': (b, s.lam(32.)), 'goals 20%': (.8 * b + .2 * bg, s.lam()), 'goals 40%': (.6 * b + .4 * bg, s.lam()), 'no usage or own shots': (b, s.lam(20., 1e7))}
            for nm, (rhs, lam) in runs.items():
                sol = solve(A, rhs, lam); s.put(nm, k, s.beta(sol))
                if k == 0: s.put(nm + ' | whole season ahead', 0, s.beta(sol), False)
                if nm == 'today': np.save(work / f'beta_{T}_{k}.npy', s.beta(sol)); base = sol
            if not dn:                                                             # heavier tails: stars are pulled in less than the crowd
                m = 2 * s.n
                for nu in (3., 6.):
                    sol = base
                    sc = np.sqrt(np.mean(sol[:m] ** 2))
                    for _ in range(4):
                        l = s.lam(); q = (nu + 1) / (nu + (sol[:m] / sc) ** 2); l[:m] = 20 * q / q.mean(); sol = solve(A, b, l)
                    s.put(f'heavy tails {nu:g}', k, s.beta(sol))
    d, mse = s.frame(); d.to_parquet(work / f'linear_{T}.parquet'); pd.Series(mse).to_json(work / f'linear_{T}.json'); return T, s.n, round(time.time() - t0)


def fade(T):
    """How fast should older seasons count for less, and how much shrinkage goes with that? Keeps the ratings for later steps."""
    t0 = time.time(); D = V.load(root); s = Bench(D, T)
    for k in range(NB):
        be = np.load(work / f'beta_{T}_{k}.npy'); s.put('today', k, be)
        if k == 0: s.put('today | whole season ahead', 0, be, False)
        for r in (.65, .5, .35):
            A, b = s.turn(*(lambda N, v: (N, v[:, 0]))(*static_sum(s, k, {i: r ** i for i in range(5)})))
            for ev in (20., 14., 10.):
                nm = f'keep {r:g} a year, shrinkage {ev:g}'; be = s.beta(solve(A, b, s.lam(ev))); s.put(nm, k, be); np.save(work / f'beta-{r:g}-{ev:g}_{T}_{k}.npy', be)
                if k == 0: s.put(nm + ' | whole season ahead', 0, be, False)
    d, mse = s.frame(); d.to_parquet(work / f'fade_{T}.parquet'); pd.Series(mse).to_json(work / f'fade_{T}.json'); return T, round(time.time() - t0)


def drifting(T):
    t0 = time.time(); D = V.load(root); s = Bench(D, T)
    for k in range(NB):
        be = np.load(work / f'beta_{T}_{k}.npy'); s.put('today', k, be)
        if k == 0: s.put('today | whole season ahead', 0, be, False)
    for a in sys.argv[5].split(','):
        phi, ev = map(float, a.split(':')); drift(s, f'drift {phi:g}, shrinkage {ev:g}', phi, ev)
    d, mse = s.frame(); d.to_parquet(work / f'drifting_{T}.parquet'); pd.Series(mse).to_json(work / f'drifting_{T}.json'); return T, round(time.time() - t0)


def situation(T):
    """What manpower, score, home ice and fatigue alone predict for each game. Taken out of predictions and results before they are compared:
    a team that has just scored sits back, so predictions that know the score would otherwise look worse the more goals there are."""
    t = np.load(work / f'S_{T}.npz'); X = sp.load_npz(work / f'X_{T}.npz')[:, -NC:]; r = np.zeros(X.shape[0]); b = t['b']
    for k in range(NB): r[b == k] = X[b == k] @ np.load(work / f'beta_{T}_{k}.npy')[-NC:]
    return np.bincount(t['g'], r * t['w'] * np.where(t['home'] == 1, 1, -1))


def report(kind, base='today'):
    R = []
    for f in sorted(work.glob(f'{kind}_20??.parquet')):
        q = pd.read_parquet(f); c = [x for x in q if x not in ('season', 'block')]; q[c] = q[c].sub(situation(int(f.stem[-4:])), axis=0); R.append(q)
    R = pd.concat(R); ms = {int(f.stem[-4:]): pd.read_json(f, typ='series') for f in work.glob(f'{kind}_20??.json')}
    names = [c for c in R.columns if c not in ('xg', 'goals', 'season', 'block')]; rng = np.random.default_rng(0)
    for lab, q in (('tuning, to 2018', R[R.season <= 2018]), ('test, 2019-25', R[R.season.between(2019, 2025)]), ('2026', R[R.season == 2026])):
        if not len(q): continue
        I = rng.integers(0, len(q), (400, len(q))); t = {}; cz = lambda a, b: ((a - a.mean(1, keepdims=True)) * (b - b.mean(1, keepdims=True))).mean(1) / a.std(1) / b.std(1); y = q.xg.values[I]
        for n in [x for x in names if q[x].notna().all()]:                      # settings tried on some seasons only are left out elsewhere
            ref = base + (' | whole season ahead' if 'whole season' in n else ''); d = cz(q[n].values[I], y) - cz(q[ref].values[I], y); se = [ms[z][n] - ms[z][ref] for z in q.season.unique()] if 'whole' not in n else [np.nan]
            t[n] = {'xG r': q[n].corr(q.xg), 'goals r': q[n].corr(q.goals), 'xG gain': q[n].corr(q.xg) - q[ref].corr(q.xg), 'lo': np.percentile(d, 2.5), 'hi': np.percentile(d, 97.5), 'seasons better': sum(z[n].corr(z.xg) > z[ref].corr(z.xg) for _, z in q.groupby('season')), 'stretch error x1000': 1000 * np.mean(se)}
        print(lab, len(q), 'games'); print(pd.DataFrame(t).T.round(4).to_string())


if __name__ == '__main__':
    mode = sys.argv[3]; t0 = time.time()
    if mode == 'build':
        with cf.ProcessPoolExecutor(5) as ex:
            for o in ex.map(build, range(2009, 2027)): print(o, flush=True)
    elif mode in ('linear', 'drifting', 'fade'):
        with cf.ProcessPoolExecutor(4) as ex:
            for o in ex.map(globals()[mode], map(int, sys.argv[4].split(','))): print(o, flush=True)
    if mode != 'build': report(sys.argv[4] if mode == 'report' else mode)
    print('seconds', round(time.time() - t0))
