"""How much of a rating is left one to five seasons later, and how much of the growth with age shows up. Used by project.py.
Ratings after season T are fitted to how players then played: even strength and special teams fade separately, yearly aging is added up,
and the level of each kind of player is left free (forwards and defensemen offset each other, so it carries no news). Writes output/growth.json.
test_growth.py shows the aging part holds on seasons it was not fitted to. Usage: growth.py <project>"""
import sys, json
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import value as V, aging as A


def added(t, age, F, h):
    """Yearly changes added up over the next h seasons, per hour: offense, defense (positive is good)."""
    y = lambda c, a: np.interp(np.clip(a, 19, 39), t.index, t[c]); return [np.where(F, *(sum(y(f'{k}_{p}', age + j) for j in range(1, h + 1)) for p in 'FD')) for k in ('off', 'def')]


def one(T):
    D = V.load(root); f = V.fit(D, T); D.pop('_cross'); t = pd.read_csv(root / 'output/value_aging.csv', index_col='age'); out = {}
    for h in range(1, 6):
        if T + h > 2025: break
        s = V.cross(D, T + h); D.pop('_cross'); ids = s['ids']; n = len(ids); m = 4 * n; b = V.vector(f, ids); a = A.ages(ids, T).values; known = (f.h_ev_off.reindex(ids).fillna(0).values >= 15) & ~np.isnan(a); a = np.nan_to_num(a, nan=27); F = f.F.reindex(ids).fillna(True).values.astype(bool)
        ev = np.r_[np.ones(2 * n), np.zeros(2 * n)]; g = np.zeros(m); go, gd = added(t, a, F, h); g[:n], g[n:2 * n] = go * known, -gd * known; C = [b * ev, b * (1 - ev), g]
        for q in (known & F, known & ~F, ~known & F, ~known & ~F):         # level of each kind of player, each slot
            for i in range(4): z = np.zeros(m); z[i * n:(i + 1) * n] = q; C.append(z)
        Q = np.column_stack(C); x = slice(m, None); N = s['N']; E = np.linalg.pinv(N[x, x]); c = N[x, :m] @ Q; v = s['v']['flurry']
        out[T, h] = (Q.T @ N[:m, :m] @ Q - c.T @ E @ c, Q.T @ v[:m] - c.T @ E @ v[x])
    return out


if __name__ == '__main__':
    R = {}
    with cf.ProcessPoolExecutor(5) as ex:
        for o in ex.map(one, range(2024, 2010, -1)): R |= o
    out = {}
    for h in range(1, 6):
        ks = [k for k in R if k[1] == h]; N = sum(R[k][0] for k in ks); g = np.linalg.solve(N + 1e-9 * np.trace(N) * np.eye(len(N)), sum(R[k][1] for k in ks))
        out[str(h)] = {'even': float(g[0]), 'special': float(g[1]), 'growth': float(g[2])}
    print(pd.DataFrame(out).round(3).to_string()); json.dump(out, open(root / 'output/growth.json', 'w'), indent=1)
