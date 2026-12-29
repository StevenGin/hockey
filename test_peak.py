"""Do playing styles or body sizes peak at different ages? Each group gets its own age curve; the change is for its typical member,
against the league's average player at the position. Peak = the starting age where the change over h years is zero, plus h / 2.
Then: do separate curves predict later seasons better than one curve per position? Styles and sizes come from test_size.py.
Usage: test_peak.py <project>"""
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V, aging as A, growth as G
CUT = lambda v: np.where(v < -.45, 0, np.where(v > .45, 2, 1))
NAMES = {'style': ['F all-round', 'F scorers', 'F physical', 'F checkers', 'D shutdown', 'D offensive', 'D all-round'], 'height': ['F short', 'F medium', 'F tall', 'D short', 'D medium', 'D tall'], 'weight': ['F light', 'F medium', 'F heavy', 'D light', 'D medium', 'D heavy'], 'position': ['F', 'D']}


def one(T):
    D = V.load(root); f = V.fit(D, T); D.pop('_cross'); pos = D['skaters'].drop_duplicates('playerId', keep='last').set_index('playerId').F; L = pd.read_parquet(root / 'data/clean/_styles.parquet').xs(T, level=1); out = {}; w0 = G.hours(D, T).reindex(f.index).fillna(0).values; F0 = pos.reindex(f.index).fillna(True).values.astype(bool); B = V.vector(f, np.asarray(f.index)); k = len(f); mid = [[np.average(s * B[lo:lo + k][p], weights=w0[p]) for s, lo in ((1, 0), (-1, k))] for p in (F0, ~F0)]
    for h in (1, 2, 3):
        if T + h > 2025: break
        s = V.cross(D, T + h); D.pop('_cross'); ids = s['ids']; n = len(ids); m = 4 * n; b = V.vector(f, ids); a = A.ages(ids, T).values; F = pos.reindex(ids).fillna(True).values.astype(bool); q = L.reindex(ids); known = (f.h_ev_off.reindex(ids).fillna(0).values >= 15) & ~np.isnan(a) & q['style'].notna().values; z = (np.clip(np.nan_to_num(a, nan=27), 18, 37) - 27) / 5; w = G.hours(D, T + h).reindex(ids).fillna(0).values
        r = [np.where(F, mid[0][0], mid[1][0]), np.where(F, mid[0][1], mid[1][1])]; ro, rd = (b[:n] - r[0]) * known, (-b[n:2 * n] - r[1]) * known; ev = np.r_[ro, -rd, np.zeros(2 * n)]; sp = b.copy(); sp[:2 * n] = 0; x = slice(m, None); N = s['N']; E = np.linalg.pinv(N[x, x]); v = s['v']['flurry']; g = {'position': np.where(F, 0, 1), 'style': q['style'].fillna(0).values.astype(int), 'height': CUT(np.nan_to_num(q.tall.values)) + 3 * ~F, 'weight': CUT(np.nan_to_num(q.heavy.values)) + 3 * ~F}
        for nm, lab in g.items():
            side = np.column_stack([(known & (lab == i)) * z ** p for i in range(len(NAMES[nm])) for p in range(3)] + [~known & F, ~known & ~F]).astype(float); c = side.shape[1]; Q = np.zeros((m, 2 + 2 * c)); Q[:, 0], Q[:, 1] = ev, sp; Q[:n, 2:2 + c] = side; Q[n:2 * n, 2 + c:] = -side; R = N[x, :m] @ Q
            tot = [[(np.r_[w * F * y, w * ~F * y].reshape(2, -1) @ side) for y in (1,)][0], np.array([[(w * p * y).sum() for y in (1, ro, rd)] for p in (F, ~F)]), np.array([[(w * known * (lab == i) * y).sum() for y in (1, ro, rd)] for i in range(len(NAMES[nm]))])]; out[nm, h, T] = (Q.T @ N[:m, :m] @ Q - R.T @ E @ R, Q.T @ v[:m] - R.T @ E @ v[x], *tot)
    return out


def curves(P, nm):
    N = sum(p[0] for p in P); g = np.linalg.lstsq(N, sum(p[1] for p in P), rcond=1e-10)[0]; k = len(NAMES[nm]); c = 3 * k + 2; a = np.arange(19, 36.01, .1); z = (a - 27) / 5; out = []
    for i in range(k):
        j = 0 if NAMES[nm][i][0] == 'F' else 1; y = 0
        for s in (0, 1):
            t = g[2 + s * c:2 + (s + 1) * c]; base = sum((p[2][j] @ t + g[0] * p[3][j, s + 1]) / p[3][j, 0] for p in P) / len(P); own = sum(p[4][i, s + 1] for p in P) / sum(p[4][i, 0] for p in P); y = y + t[3 * i] + t[3 * i + 1] * z + t[3 * i + 2] * z ** 2 - base + (g[0] - 1) * own
        out.append(y)
    return a, np.array(out)


def peak(a, y, h):
    i = np.where((y[:-1] > 0) & (y[1:] <= 0))[0]; return a[i[0]] + h / 2 if len(i) else (a[0] if y[0] <= 0 else a[-1]) + h / 2


def free(p, k):
    c = 3 * k + 2; L = np.zeros((len(p[1]), 2 * k + 4)); i = 0
    for s in (0, 1):
        for q in [3 * j for j in range(k)] + [3 * k, 3 * k + 1]: L[2 + s * c + q, i] = 1; i += 1
    B = p[0] @ L; X = np.linalg.pinv(L.T @ B); return p[0] - B @ X @ B.T, p[1] - B @ X @ (L.T @ p[1])


if __name__ == '__main__':
    R = {}
    with cf.ProcessPoolExecutor(6) as ex:
        for o in ex.map(one, range(2024, 2010, -1)): R |= o
    for nm, lab in NAMES.items():
        rows = {}
        for h in (1, 2, 3):
            ks = [k for k in R if k[0] == nm and k[1] == h]; a, y = curves([R[k] for k in ks], nm); J = np.array([[peak(a, c, h) for c in curves([R[k] for k in ks if k != o], nm)[1]] for o in ks]); se = np.sqrt((len(ks) - 1) / len(ks) * ((J - J.mean(0)) ** 2).sum(0))
            for i, l in enumerate(lab): q = 17 if l[0] == 'F' else 23; at = lambda x: q * np.interp(x, a, y[i]) / h; rows.setdefault(l, {}).update({f'peak {h}y': peak(a, y[i], h), f'+- {h}y': 2 * se[i], f'a year at 21, {h}y': at(21), f'at 31, {h}y': at(31)})
        print('\n' + nm); print(pd.DataFrame(rows).T.round(1).to_string())
        if nm == 'position': continue
        e = []
        for h in (1, 2, 3):
            k = len(lab); c = 3 * k + 2; own = [0, 1] + [2 + s * c + 3 * i + p for s in (0, 1) for i in range(k) for p in (1, 2)]; S = np.zeros((2 + 2 * c, 10)); S[0, 0] = S[1, 1] = 1
            for s in (0, 1):
                for i, l in enumerate(lab):
                    for p in (1, 2): S[2 + s * c + 3 * i + p, 2 + 4 * s + 2 * (l[0] == 'D') + p - 1] = 1          # one curve per position
            tr, te = ([free(R[x], k) for x in R if x[0] == nm and x[1] == h and (x[1] + x[2] <= 2018) == b] for b in (True, False)); N, v = sum(p[0] for p in tr), sum(p[1] for p in tr); f1 = S @ np.linalg.lstsq(S.T @ N @ S, S.T @ v, rcond=1e-12)[0]; f2 = np.zeros(len(v)); f2[own] = np.linalg.lstsq(N[np.ix_(own, own)], v[own], rcond=1e-12)[0]; d = [np.array([2 * g @ q - g @ M @ g for M, q in te]) for g in (f1, f2)]; e.append(f'{h}y {100 * (d[1].sum() / d[0].sum() - 1):+.1f}% ({(d[1] > d[0]).sum()} of {len(te)} seasons)')
        print('separate curves against one per position, seasons from 2019:', ', '.join(e))
