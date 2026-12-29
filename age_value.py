"""Aging on the new ratings: how even-strength expected goals next season differ from the rating, by age.
The numbers are changes in one year. Projections several years ahead are measured on their own in growth.py.
Fitted on target seasons to 2018, tested on 2019-20 to 2025-26, then refitted on all for the published projection.
Also measures each age group on its own, with no curve forced on it, for the charts on the website.
Usage: age_value.py <project>"""
import sys
from pathlib import Path
import concurrent.futures as cf
import numpy as np, pandas as pd
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import value as V, aging as A
BINS = [(0, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32), (33, 34), (35, 36), (37, 60)]; NB = len(BINS); REF = 3


def basis(a):
    a = (np.clip(a, 19, 39) - 27) / 5
    return np.c_[a, a ** 2]


def one(Y):
    D = V.load(root); f = V.fit(D, Y - 1); s = V.cross(D, Y); ids = s['ids']; n = len(ids); m = 4 * n; b = V.vector(f, ids)
    a = A.ages(ids, Y).values; F = D['skaters'][(D['skaters'].season == Y) & (D['skaters'].situation == 'all')].set_index('playerId').F.reindex(ids).fillna(True).values.astype(bool)
    known = (f.h_ev_off.reindex(ids).fillna(0).values >= 15) & ~np.isnan(a); B = basis(np.nan_to_num(a, nan=27)); new = ~known
    side = np.c_[B * (known & F)[:, None], B * (known & ~F)[:, None], new & F, new & ~F].astype(float); k = side.shape[1]
    G = np.zeros((m, 2 * k)); G[:n, :k] = side; G[n:2 * n, k:] = -side
    x = slice(m, None); N = s['N']; E = np.linalg.pinv(N[x, x]); Q = np.c_[b, G]; c = N[x, :m] @ Q
    o = {t: (Q.T @ s['v'][t][:m] - c.T @ E @ s['v'][t][x], s['yy'][t] - s['v'][t][x] @ E @ s['v'][t][x]) for t in ('flurry', 'goals')}
    q = np.round(np.nan_to_num(a, nan=27)); side = np.column_stack([known & p & (q >= l) & (q <= h) for p in (F, ~F) for l, h in BINS] + [new & F, new & ~F]).astype(float); G = np.zeros((m, 2 * side.shape[1])); G[:n, :side.shape[1]] = side; G[n:2 * n, side.shape[1]:] = -side; P = np.c_[b, G]; e = N[x, :m] @ P; v = s['v']['flurry']; E = np.linalg.pinv(N[x, x], rcond=1e-10)
    return Y, dict(N=Q.T @ N[:m, :m] @ Q - c.T @ E @ c, **o, groups=(P.T @ N[:m, :m] @ P - e.T @ E @ e, P.T @ v[:m] - e.T @ E @ v[x], side[:, :2 * NB].sum(0)))


def groups(R):
    """Next season against the rating for each age group, minus the same for ages 27-28. Columns: offense and defense, forwards then defensemen."""
    N, v = (sum(r['groups'][i] for r in R) for i in (0, 1)); k = (len(v) - 1) // 2; g = np.linalg.lstsq(N[1:, 1:] + 1e-6 * np.eye(2 * k), v[1:] - N[1:, 0], rcond=None)[0]; c = [g[s * k + p * NB:s * k + (p + 1) * NB] for s in (0, 1) for p in (0, 1)]; return np.column_stack([q - q[REF] for q in c])


def coef(R, ys):
    N = sum(R[y]['N'] for y in ys); v = sum(R[y]['flurry'][0] for y in ys)
    return np.linalg.solve(N[1:, 1:] + 1e-6 * np.eye(12) * np.trace(N[1:, 1:]), v[1:] - N[1:, 0])


def r(R, ys, g, t):
    w = np.r_[1, g]; w[[5, 6, 11, 12]] = 0
    return 100 * sum(w @ R[y][t][0] for y in ys) / np.sqrt(sum(w @ R[y]['N'] @ w for y in ys) * sum(R[y][t][1] for y in ys))


if __name__ == '__main__':
    with cf.ProcessPoolExecutor(4) as ex:
        R = dict(ex.map(one, range(2011, 2027)))
    TR, TE = range(2011, 2019), range(2019, 2026); g = coef(R, TR); z = np.zeros(12)
    for t in ('flurry', 'goals'):
        print(t, f'2019-25 without age {r(R, TE, z, t):.3f} with {r(R, TE, g, t):.3f}; better in', sum(r(R, [y], g, t) > r(R, [y], z, t) for y in TE), f'of 7; 2026 {r(R, [2026], z, t):.3f} to {r(R, [2026], g, t):.3f}')
    h = coef(R, [*TR, *TE]); ages = np.arange(19, 40); B = basis(ages)
    C = pd.DataFrame({'off_F': B @ h[:2], 'off_D': B @ h[2:4], 'def_F': B @ h[6:8], 'def_D': B @ h[8:10]}, index=pd.Index(ages, name='age'))
    g2 = pd.DataFrame({'off_F': B @ g[:2], 'off_D': B @ g[2:4], 'def_F': B @ g[6:8], 'def_D': B @ g[8:10]}, index=ages)
    print('xG per 60 against age 27, all seasons | fitted to 2018'); print(pd.concat([C, g2], axis=1).loc[[19, 22, 25, 28, 31, 34, 37]].round(3).to_string()); C.to_csv(root / 'output/value_aging.csv'); g2.rename_axis('age').to_csv(root / 'data/clean/_aging_2018.csv')        # the second is for testing projections
    L = [R[y] for y in (*TR, *TE)]; n = len(L); g = groups(L); J = np.array([groups(L[:i] + L[i + 1:]) for i in range(n)]); se = np.sqrt((n - 1) / n * ((J - J.mean(0)) ** 2).sum(0)); num = sum(r['groups'][2] for r in L); c = ['off_F', 'off_D', 'def_F', 'def_D']          # error from leaving out one season at a time
    W = pd.DataFrame(np.c_[g, 2.14 * se], columns=c + [x + '_range' for x in c]).assign(n_F=num[:NB].astype(int), n_D=num[NB:].astype(int)); W.insert(0, 'ages', [f'{l}-{h}' if l and h < 60 else f'{h} and under' if not l else f'{l}+' for l, h in BINS]); print('by age group, against 27-28, with 95% range'); print(W.round(3).to_string(index=False)); W.round(4).to_csv(root / 'output/value_aging_groups.csv', index=False)
