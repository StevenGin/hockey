"""How goalie ratings and workloads hold up one to five seasons later. Used by project.py. Writes output/goalie_growth.json.
Rating: the share of a gap to average that is left after h seasons is keep ** h, fitted on goalies who still played.
Workload: share of the team's ice time later, from today's share, age and rating. Goalies who left the league count as zero.
Age is not used for the rating: it did not predict later seasons better (printed below). Usage: goalie_growth.py <project>"""
import sys, json
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
from scipy.optimize import least_squares
import value as V, model as M, aging as A
U = 2.9 * 50                                            # goals per 50 games for one goal saved per expected goal


def share(b, s0, age, value, h):
    """Expected share of the team's ice time h seasons later. value is goals saved per 50 games."""
    s0, age, h = (np.asarray(x, float) for x in (s0, age, h)); old = sum(np.where(h >= j, np.maximum(age + j - 27, 0), 0) for j in range(1, 6))
    return np.clip(np.clip(b[2] * np.minimum(s0 / .1, 1) + b[3] * s0 + b[4] * np.asarray(value, float) * np.minimum(s0 / .1, 1), 0, 1) * np.exp(-b[0] * h - b[1] * old), 0, .8)


def assumed(q): return q.s0 * np.clip(1 - .05 * q.h - .04 * np.maximum(q.age + q.h - 34, 0), 0, 1)      # what was used before


def pairs():
    D = V.load(root); g = D['goalies']; g = g[g.situation == 'all'].copy()
    if D.get('g_rink') is not None: g['xGoals'] = g.xGoals * D['g_rink'].reindex(pd.MultiIndex.from_frame(g[['playerId', 'season']])).fillna(1).values
    z = g.groupby('season')[['goals', 'xGoals', 'icetime']].sum(); g['x'] = g.xGoals * g.season.map(z.goals / z.xGoals); g['s'] = g.x - g.goals; g['share'] = g.icetime / g.season.map(z.icetime / g.groupby('season').team.nunique()); act = g.set_index(['season', 'playerId'])[['x', 's', 'share']]; rows = []
    for T in range(2010, 2025):
        G = M.rate_goalies(D, T); a = A.ages(G.index, T); s0 = act.share.xs(T).reindex(G.index)
        for h in range(1, min(5, 2025 - T) + 1):
            q = act.xs(T + h).reindex(G.index).fillna(0); rows.append(pd.DataFrame({'id': G.index, 'h': h, 'Y': T + h, 'r': (G.gsax60 / (G.xg.sum() / G.hrs.sum())).values, 'age': a.values, 's0': s0.values, 'x': q.x.values, 's': q.s.values, 'sh': q.share.values}))
    R = pd.concat(rows, ignore_index=True); return R[R.age.notna() & R.s0.notna()]


def rating(b, q, age): return b[1] ** q.h * q.r + (b[0] + (b[2] * (q.age + q.h - 29) if age else 0)) / U


def fit_rating(R, age=False):
    q = R[R.x > 0]; return least_squares(lambda b: (q.s / q.x - rating(b, q, age)) * np.sqrt(q.x), [0, .85] + [0] * age).x


def fit_share(R):
    q = R[R.s0 >= .1]; return least_squares(lambda b: share(b, q.s0, q.age, q.r * U, q.h) - q.sh, [.0, .03, .1, .6, .01]).x


if __name__ == '__main__':
    R = pairs(); E = []
    for Y in range(2016, 2026):                         # fitted on earlier seasons, judged on season Y
        tr, q = R[R.Y < Y], R[R.Y == Y]; p = q[q.x > 0]; w = q[q.s0 >= .1]; e = lambda f: float((p.x * (p.s / p.x - f) ** 2).sum()); b = fit_share(tr)
        E.append({'season': Y, 'average for all': e(0), 'rating': e(rating(fit_rating(tr), p, 0)), 'rating and age': e(rating(fit_rating(tr, True), p, 1)), 'workload as assumed': float(((w.sh - assumed(w)) ** 2).mean()), 'workload fitted': float(((w.sh - share(b, w.s0, w.age, w.r * U, w.h)) ** 2).mean())})
    E = pd.DataFrame(E).set_index('season'); print(E.round(4).to_string()); print('age helps the rating in', int((E['rating and age'] < E['rating']).sum()), 'of 10 seasons, total error', (E.sum() / E['average for all'].sum()).round(4)[['rating', 'rating and age']].to_dict(), '| fitted workload better in', int((E['workload fitted'] < E['workload as assumed']).sum()), 'of 10')
    out = {'keep': float(fit_rating(R)[1]), 'share': [float(x) for x in fit_share(R)]}; print(out); json.dump(out, open(root / 'output/goalie_growth.json', 'w'), indent=1)
