"""Choose the shrinkage settings on seasons up to 2017 only. Usage: tune.py <project> <F|D|rest>"""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M
D = M.load(root / 'data/clean'); t0 = time.time()
TRAIN = range(2010, 2017)   # rate on Y, score on Y+1, so 2017 is the last season touched


def line_score(p, fwd):
    """How well ratings through Y predict each line's xG difference per 60 in Y+1 (weighted correlation):
    all lines, then only lines with at least one player who changed teams."""
    num = []
    slots = ['p0', 'p1', 'p2'] if fwd else ['p0', 'p1']
    for Y in TRAIN:
        e, _ = M.on_ice(D, Y, fwd, {**M.P, **p})
        L = D['lines']; L = L[(L.season == Y + 1) & (L.position == ('line' if fwd else 'pairing')) & (L.icetime > 3600)]
        u = D['usage']; u = u[(u.kind == 'skaters') & (u.season == Y)].sort_values('icetime').groupby('playerId').team.last()
        tot = e.off5 + e.def5
        pred = sum(L[s].map(tot).fillna(tot.quantile(.2)) for s in slots)
        moved = np.logical_or.reduce([L[s].map(u).notna() & (L[s].map(u) != L.team) for s in slots])
        y = (L.scoreVenueAdjustedxGoalsFor - L.scoreVenueAdjustedxGoalsAgainst) / L.icetime * 3600
        num.append(pd.DataFrame({'p': pred, 'y': y, 'w': L.icetime, 'm': moved}))
    n = pd.concat(num); r = []
    for q in (n, n[n.m]):
        c = np.cov(q.p, q.y, aweights=q.w)
        r += [round(float(c[0, 1] / np.sqrt(c[0, 0] * c[1, 1])), 4), len(q)]
    return r


if sys.argv[2] in ('F', 'D'):
    for lt in (10, 60, 300, 2000):
        for lp in (3, 8, 20, 60):
            print(sys.argv[2], 'team', lt, 'player', lp, line_score(dict(lam_player=lp, lam_team=lt), sys.argv[2] == 'F'), flush=True)
else:
    s = D['skaters'].copy(); s['xg'] = s.I_F_xGoals * s.season.map(D['xg_scale'])

    def best(num, den, base, ks):
        """num/den per player for past window and next season; pick k minimising next-season squared error."""
        out = {k: 0. for k in ks}
        for Y in TRAIN:
            w = M.window(base, Y); a = M.wsum(w, [num, den]); b = base[base.season == Y + 1].set_index('playerId')
            lg = a[num].sum() / a[den].sum(); j = a.join(b[[num, den]], rsuffix='_n', how='inner'); j = j[j[den + '_n'] > 0]
            lgn = b[num].sum() / b[den].sum()
            for k in ks:
                est = (j[num] - lg * j[den]) / (j[den] + k)
                out[k] += float((j[den + '_n'] * (j[num + '_n'] / j[den + '_n'] - lgn - est) ** 2).sum())
        m = min(out.values())
        return {k: round(v / m, 5) for k, v in out.items()}
    a = s[s.situation == 'all'].copy(); a['fin'] = a.I_F_goals - a.xg
    ks = (5, 10, 20, 30, 45, 70, 120, 1e6)
    print('finish F', best('fin', 'xg', a[a.F], ks)); print('finish D', best('fin', 'xg', a[~a.F], ks))
    for sit, col, nm in (('5on4', 'OnIce_F_xGoals', 'pp'), ('4on5', 'OnIce_A_xGoals', 'pk')):
        b = s[s.situation == sit].copy(); b['h'] = b.icetime / 3600; b['v'] = b[col]
        print(nm, best('v', 'h', b, (1, 2, 4, 8, 16, 32, 1e6)))
    a['h'] = a.icetime / 3600; a['net'] = a.penaltiesDrawn - a.penalties
    print('pens', best('net', 'h', a, (2, 4, 8, 16, 32, 64, 1e6)))
    g = D['goalies'][D['goalies'].situation == 'all'].copy(); q = g.groupby('season')[['goals', 'xGoals']].sum()
    g['xg'] = g.xGoals * g.season.map(q.goals / q.xGoals); g['sv'] = g.xg - g.goals
    print('goalie', best('sv', 'xg', g, (25, 50, 100, 200, 400, 800, 1e6)))
print('seconds', round(time.time() - t0))
