"""Tune the matchup model on seasons to 2017, or compare models on 2019-2025. Usage: tune_matchup.py <project> <tune|test> [lam_mbox]
Score: correlation (x100) between predicted and actual 5v5 expected goals over every stretch of play in the NEXT season,
given score and home ice. Single stretches are mostly luck, so only differences between models matter."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M
D = M.load(root / 'data/clean'); t0 = time.time()


def pieces(eff, Y1, zones=False):
    """Sums needed to score offense/defense effects on season Y1, after removing score state and home ice (and zone starts if asked)."""
    s = D['stints'](Y1); n = len(s['ids']); N, v = s['XX'], s['Xy'] * D['xg_scale'][Y1]
    lo = eff[eff.h5 < 15][['off5', 'def5']].mean() if (eff.h5 < 15).any() else eff[['off5', 'def5']].quantile(.2)
    e = eff[['off5', 'def5']].reindex(s['ids']).fillna(lo)
    b = np.r_[e.off5.values, -e.def5.values]; k = 2 * n
    x = slice(k, k + (12 if zones else 8))
    Ei = np.linalg.pinv(N[x, x], rcond=1e-8, hermitian=True); c = N[x, :k] @ b
    return np.array([b @ N[:k, :k] @ b - c @ Ei @ c, b @ v[:k] - c @ Ei @ v[x], s['yy'] * D['xg_scale'][Y1] ** 2 - v[x] @ Ei @ v[x]])


r = lambda q: 100 * q[1] / np.sqrt(q[0] * q[2])
if sys.argv[2] == 'tune':
    for z in (False, True):
        for lm in (20, 35, 60):
            q = sum(pieces(M.on_ice_matchup(D, Y, {**M.P, 'lam_match': lm, 'zones': z}), Y + 1) for Y in range(2010, 2017))
            print(f'TRAIN zones {z} player {lm}: r {r(q):.3f} slope {q[1] / q[0]:.2f}', flush=True)
    e = M.on_ice_matchup(D, 2026, M.P).attrs['zone_effects']
    print('xG per 60 for the attacking team after: OZ faceoff 0-15s, DZ 0-15s, OZ 15-40s, DZ 15-40s, vs other play'); print(e.round(2))
else:
    V = {'without zone starts': False, 'with zone starts': True}
    E = {k: {Y: M.on_ice_matchup(D, Y, {**M.P, 'zones': z}) for Y in range(2018, 2025)} for k, z in V.items()}
    for zs in (False, True):
        for k in V:
            q = [pieces(E[k][Y], Y + 1, zs) for Y in E[k]]
            print(f'TEST scored {"after" if zs else "without"} removing zone effects | {k:20s} r {r(sum(q)):.3f} slope {sum(q)[1] / sum(q)[0]:.2f}', [round(float(r(x)), 2) for x in q])
print('seconds', round(time.time() - t0))