"""Where a skater's rating goes over the next one to five seasons. Used by project.py. Writes output/growth.json.
Ratings after season T are fitted to how those players then did, each number of years ahead on its own:
  later = even * keep + special * keep + curve(age, position)
Everything is against the average player at the position in the later season, so the age at which players start to slip is measured,
not assumed. Players who left the league are not seen, so after the peak the curve is not allowed to turn back up.
Prints a test on seasons from 2019 with everything fitted to 2018. Usage: growth.py <project>"""
import sys, json
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V, aging as A
AGES = np.arange(18, 41); K = len(AGES); W = 2 * K + 2; Z = (AGES - 27) / 5


def hours(D, Y):
    s = D['skaters']; s = s[(s.season == Y) & (s.situation == '5on5')]; return s.groupby('playerId').icetime.sum() / 3600


def one(T):
    D = V.load(root); f = V.fit(D, T); D.pop('_cross'); pos = D['skaters'].drop_duplicates('playerId', keep='last').set_index('playerId').F; out = {}; w0 = hours(D, T).reindex(f.index).fillna(0).values; F0 = pos.reindex(f.index).fillna(True).values.astype(bool); B = V.vector(f, np.asarray(f.index)); k = len(f); mid = np.array([[np.average(B[:k][p], weights=w0[p]), np.average(-B[k:2 * k][p], weights=w0[p])] for p in (F0, ~F0)])
    for h in range(1, 6):
        if T + h > 2025: break
        s = V.cross(D, T + h); D.pop('_cross'); ids = s['ids']; n = len(ids); m = 4 * n; b = V.vector(f, ids); a = A.ages(ids, T).values; known = (f.h_ev_off.reindex(ids).fillna(0).values >= 15) & ~np.isnan(a); a = np.clip(np.nan_to_num(a, nan=27), 18, 40); F = pos.reindex(ids).fillna(True).values.astype(bool)
        side = np.column_stack([known & p & (np.round(a) == q) for p in (F, ~F) for q in AGES] + [~known & F, ~known & ~F]).astype(float); G = np.zeros((m, 2 * W)); G[:n, :W] = side; G[n:2 * n, W:] = -side
        ev = np.zeros(m); c0 = np.where(F, *mid[:, 0][:, None]), np.where(F, *mid[:, 1][:, None]); ev[:n] = (b[:n] - c0[0]) * known; ev[n:2 * n] = (b[n:2 * n] + c0[1]) * known; sp = b.copy(); sp[:2 * n] = 0
        Q = np.column_stack([ev, sp, G]); x = slice(m, None); N = s['N']; E = V.inverse(N[x, x]); c = N[x, :m] @ Q; v = s['v']['flurry']; w = hours(D, T + h).reindex(ids).fillna(0).values; r = [side.T @ (w * y) for y in (ev[:n], -ev[n:2 * n])]
        out[T, h] = dict(N=Q.T @ N[:m, :m] @ Q - c.T @ E @ c, v=Q.T @ v[:m] - c.T @ E @ v[x], w=side.T @ w, r=r)
    return out


def shape(deg):
    """Smooth curves over age for offense and defense, forwards and defensemen."""
    B = np.column_stack([Z ** i for i in range(deg + 1)]); d = deg + 1; S = np.zeros((2 + 2 * W, 2 + 2 * (2 * d + 2))); S[:2, :2] = np.eye(2)
    for s in (0, 1):
        r, c = 2 + s * W, 2 + s * (2 * d + 2); S[r:r + K, c:c + d] = S[r + K:r + 2 * K, c + d:c + 2 * d] = B; S[r + 2 * K, c + 2 * d] = S[r + 2 * K + 1, c + 2 * d + 1] = 1
    return S


def fit(R, S):
    N = S.T @ sum(r['N'] for r in R) @ S; return S @ np.linalg.solve(N + 1e-9 * np.trace(N) * np.eye(len(N)), S.T @ sum(r['v'] for r in R))


def curve(g, R):
    """Change by age for a player rated exactly average, offense plus defense per hour, with the later season's average player at zero."""
    out = []
    for p in (0, 1):
        i = slice(p * K, (p + 1) * K); c = 0
        for s in (0, 1): t = g[2 + s * W:2 + (s + 1) * W]; c = c + t[i] - np.mean([((r['w'][i] * t[i]).sum() + g[0] * r['r'][s][i].sum() + r['w'][2 * K + p] * t[2 * K + p]) / (r['w'][i].sum() + r['w'][2 * K + p]) for r in R])
        out.append(c)
    return np.array(out)


def turn(c):
    i = [j for j in range(2, K - 1) if c[j] > 0 >= c[j + 1]]; return round(float(AGES[i[0]] + c[i[0]] / (c[i[0]] - c[i[0] + 1])), 1) if i else None


def free(r):
    """The same totals with the level of each kind of player left open, so only differences by age are judged."""
    L = np.zeros((2 + 2 * W, 8))
    for i in range(4): s, p = divmod(i, 2); L[2 + s * W + p * K:2 + s * W + (p + 1) * K, i] = L[2 + s * W + 2 * K + p, i + 4] = 1
    B = r['N'] @ L; P = V.inverse(L.T @ B); return r['N'] - B @ P @ B.T, r['v'] - B @ P @ (L.T @ r['v'])


if __name__ == '__main__':
    R = {}
    with cf.ProcessPoolExecutor(7) as ex:
        for o in ex.map(one, range(2024, 2010, -1)): R |= o
    S = shape(2); I = np.eye(2 + 2 * W)[:, :2]; old = pd.read_csv(root / 'data/clean/_aging_2018.csv', index_col='age'); out = {}; rows = []
    for h in range(1, 6):
        o = np.zeros((2 + 2 * W, 1))
        for s, k in enumerate(('off', 'def')): o[2 + s * W:2 + s * W + 2 * K, 0] = np.concatenate([sum(np.interp(np.clip(AGES + j, 19, 39), old.index, old[f'{k}_{p}']) for j in range(1, h + 1)) for p in 'FD'])
        tr, te = ([free(r) for k, r in R.items() if k[1] == h and (sum(k) <= 2018) == a] for a in (True, False)); e = {}
        for nm, M in (('no age', I), ('yearly changes added up', np.c_[I, o]), ('this curve', S[:, [0, 1, 3, 4, 6, 7, 11, 12, 14, 15]])):          # without the level columns, which are open here
            g = M @ np.linalg.lstsq(M.T @ sum(r[0] for r in tr) @ M, M.T @ sum(r[1] for r in tr), rcond=1e-12)[0]; e[nm] = np.array([2 * g @ v - g @ N @ g for N, v in te])
        rows.append({'years ahead': h, **{nm: 100 * x.sum() / e['no age'].sum() for nm, x in e.items()}, 'curve beats no age': f"{(e['this curve'] > e['no age']).sum()} of {len(te)}"})
        al = [r for k, r in R.items() if k[1] == h]; g = fit(al, S); c = curve(g, al); t = [turn(x) for x in c]; c[:, K - 5:] = c[:, [K - 5]]; c[:, 9:] = np.minimum.accumulate(c[:, 9:], axis=1)          # flat past 36, never rising after 27
        out[str(h)] = {'even': round(float(g[0]), 6), 'special': round(float(g[1]), 6), 'F': c[0].round(4).tolist(), 'D': c[1].round(4).tolist(), 'turns_F': t[0], 'turns_D': t[1]}
    print('explained on seasons from 2019, fitted to 2018, no age = 100'); print(pd.DataFrame(rows).round(1).to_string(index=False)); print(pd.DataFrame(out).drop(['F', 'D']).to_string()); print('change over the years for an average player, goals per 82'); print(pd.DataFrame({f'{p}{h}': np.array(o[p]) * (17 if p == 'F' else 23) for p in 'FD' for h, o in out.items()}, index=AGES).round(2).to_string())
    json.dump({'ages': AGES.tolist(), **out}, open(root / 'output/growth.json', 'w'), indent=1)
