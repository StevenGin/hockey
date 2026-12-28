"""The ideas that helped, put together, on the bench in onice_lab.py (needs its linear and fade steps).
Older seasons count half as much each year; pairs get chemistry; good defense takes more away from good attacks.
All settings come from seasons to 2018. Usage: onice_combined.py <project> <work folder> combined <T,T,..>"""
import sys, time
from pathlib import Path
root, work = Path(sys.argv[1]), Path(sys.argv[2]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd, scipy.sparse as sp
import value as V, onice_lab as L, onice_lab2 as L2
from onice_lab import NB, NC
KEEP, LAM, MATCH = .5, 100., (-.189, -.270)          # season fade, pair shrinkage, attack x defending forwards and attack x defensemen (fitted to 2018)


def combined(T):
    t0 = time.time(); D = V.load(root); s = L2.bench(D, T); p = L2.Past(T); n = p.n; now = p.now; F = D['skaters'].groupby('playerId').F.last().reindex(p.ids).fillna(True).values.astype(bool); sides = []
    for Q in (p.A, p.B):
        inv, m, R, K, kind = L2.units(Q, n, F); keys, col = np.unique(K, return_inverse=True); kd = np.zeros(len(keys), int); kd[col] = kind; Z = sp.csr_matrix((np.ones(len(R), np.float32), (R, col)), (m, len(keys)))[:, kd < 3]; sides.append((inv, m, Z))
    A, B = p.A[now], p.B[now]; full = ((A >= 0).sum(1) == 5) & ((B >= 0).sum(1) == 5); w = p.w[now]
    for k in range(NB):
        old = p.base(k)[now]; be = np.load(work / f'beta-0.5-20_{T}_{k}.npy'); base = np.concatenate([p.X[y] @ be[p.cols[y]] for y in p.S]); new = base[now]
        W = np.where(now, p.b < k, True) * KEEP ** np.maximum(p.T - p.yr - (k == 0), 0) * p.w; res = np.where(p.w > 0, p.y / p.w - base, 0) * W; pair = 0
        for inv, m, Z in sides:
            uw, ur = np.bincount(inv, W, m), np.bincount(inv, res, m); on = uw > 0; c = Z.T @ uw > .5; e = np.zeros(Z.shape[1]); e[c] = L2.cg(Z[on][:, c], uw[on], ur[on], LAM); pair = pair + (Z @ e)[inv[now]]
        o = np.r_[be[:n], 0][A].sum(1); df = -np.r_[be[n:2 * n] * F, 0][B].sum(1); dd = -np.r_[be[n:2 * n] * ~F, 0][B].sum(1); c = lambda v: v - np.average(v[full], weights=w[full]); mt = c(o) * (MATCH[0] * c(df) + MATCH[1] * c(dd))
        for nm, v in {'today': old, 'faster fade': new, '+ matchup': new + mt, '+ chemistry': new + pair, '+ both': new + pair + mt}.items(): s.save(nm, k, v)
    L2.finish(s, 'combined'); return T, round(time.time() - t0)


if __name__ == '__main__':
    t0 = time.time()
    with cf.ProcessPoolExecutor(int(sys.argv[5]) if len(sys.argv) > 5 else 3) as ex:
        for o in ex.map(combined, map(int, sys.argv[4].split(','))): print(o, flush=True)
    L.report('combined'); L.report('combined', 'faster fade'); print('seconds', round(time.time() - t0))
