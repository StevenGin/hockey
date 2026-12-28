"""Do players' ratings move with age the way the projections say? Ratings after season T against play one to five seasons later, even strength.
The yearly changes are fitted on seasons to 2018 (age_value.py), so later targets are unseen. Usage: test_growth.py <project>"""
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V, aging as A
CURVE = pd.read_csv(root / 'data/clean/_aging_2018.csv', index_col='age')
GROUPS = (('under 23', 0, 23), ('23-26', 23, 27), ('27-29', 27, 30), ('30+', 30, 60))


def curve(col, a):
    return np.interp(np.clip(a, 19, 39), CURVE.index, CURVE[col])


def one(T):
    D = V.load(root); f = V.fit(D, T); D.pop('_cross'); out = {}
    for h in range(1, 6):
        if T + h > 2025: break
        s = V.cross(D, T + h); D.pop('_cross'); ids = s['ids']; n = len(ids); m = 4 * n; b = V.vector(f, ids); b[2 * n:] = 0; a = A.ages(ids, T).values; known = (f.h_ev_off.reindex(ids).fillna(0).values >= 15) & ~np.isnan(a); a = np.nan_to_num(a, nan=27); F = f.F.reindex(ids).fillna(True).values.astype(bool); C = []
        for way in ('added up', 'as published'):
            g = np.zeros(m)
            for lo, k, sg in ((0, 'off', 1), (n, 'def', -1)):
                v = np.where(F, *((sum(curve(f'{k}_{p}', a + j) for j in range(1, h + 1)) if way == 'added up' else curve(f'{k}_{p}', a + h) - curve(f'{k}_{p}', a)) for p in 'FD')); g[lo:lo + n] = sg * v * known
            C.append(g)
        mid = []
        for q in (known & F, known & ~F, ~known & F):                       # the level of each kind of player is left free
            for lo in (0, n): z = np.zeros(m); z[lo:lo + n] = q; mid.append(z)
        for _, lo, hi in GROUPS: q = known & (a >= lo) & (a < hi); C.append(b * np.r_[q, q, q, q])
        Q = np.column_stack([b, *C, *mid]); x = slice(m, None); N = s['N']; E = np.linalg.pinv(N[x, x]); c = N[x, :m] @ Q; v = s['v']['flurry']
        out[T, h] = (Q.T @ N[:m, :m] @ Q - c.T @ E @ c, Q.T @ v[:m] - c.T @ E @ v[x], s['yy']['flurry'] - v[x] @ E @ v[x])
    return out


if __name__ == '__main__':
    R = {}
    with cf.ProcessPoolExecutor(5) as ex:
        for o in ex.map(one, range(2024, 2011, -1)): R |= o
    M = list(range(7, 13)); rows = []; gr = []
    def fit(ks, cols):
        cols = list(cols) + M; N = sum(R[k][0] for k in ks)[np.ix_(cols, cols)]; v = sum(R[k][1] for k in ks)[cols]; N = N + 1e-9 * np.trace(N) * np.eye(len(cols)); g = np.linalg.solve(N, v); return g, cols
    def match(ks, g, cols):
        return 100 * sum(g @ R[k][1][cols] for k in ks) / np.sqrt(sum(g @ R[k][0][np.ix_(cols, cols)] @ g for k in ks) * sum(R[k][2] for k in ks))
    for h in range(1, 6):
        old = [k for k in R if k[1] == h and k[0] + h <= 2018]; new = [k for k in R if k[1] == h and k[0] + h > 2018]; r = {'years ahead': h, 'seasons': len(new)}
        for nm, c in (('rating only', [0]), ('as published', [0, 2]), ('added up', [0, 1])):
            g, cols = fit(new, c); r[nm + ': kept'] = g[0]
            if len(c) > 1: r[nm + ': growth, 1 is right'] = g[1]
            if old: g0, cols = fit(old, c); r[nm + ': match'] = match(new, g0, cols)
        rows.append(r); g, _ = fit([k for k in R if k[1] == h], [1, 3, 4, 5, 6]); gr.append({'years ahead': h, 'growth': g[0], **{lab: g[i + 1] for i, (lab, _, _) in enumerate(GROUPS)}})
    print(pd.DataFrame(rows).round(3).T.to_string()); print('share of a rating kept by age, with growth added up, all seasons'); print(pd.DataFrame(gr).round(2).to_string(index=False))
