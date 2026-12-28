"""Tune and test value.py. Ratings from seasons to Y are judged on expected goals in season Y+1: given who was on the ice,
how well do they predict each stretch and each game? Tuning uses target seasons to 2017 only.
Usage: test_value.py <project> <tune|test>"""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import model as M, value as V

GRID = {'base': {}}
for a, vals in (('lam_ev', (8., 13., 30.)), ('lam_pk', (5., 50.)), ('lam_prior', (200., 1500., 5000.)), ('prior', ('none', 'toi')), ('y', ('moneypuck', 'own', 'goals')), ('before', (True,)), ('faceoffs', (True,)), ('shift', (False,))):
    for x in vals:
        GRID[f'{a}={x}'] = {a: x}
VERS = {'full model': {}, 'without shift length and minutes that night': dict(shift=False), 'without usage and own shots': dict(prior='none'),
        'with the play before': dict(before=True), 'with faceoff skill': dict(faceoffs=True), 'on MoneyPuck xG': dict(y='moneypuck')}
TARGET = 'flurry'


def pieces(N, v, yy, b, n4):
    """Correlation pieces of player predictions with xG after removing manpower, score, home ice and fatigue."""
    x = slice(n4, None); E = np.linalg.pinv(N[x, x]); c = N[x, :n4] @ b
    return np.array([b @ N[:n4, :n4] @ b - c @ E @ c, b @ v[:n4] - c @ E @ v[x], yy - v[x] @ E @ v[x]])


def r(q):
    return 100 * q[1] / np.sqrt(q[0] * q[2])


def tune(Y):
    D = V.load(root); s = V.cross(D, Y + 1); n4 = 4 * len(s['ids']); o = {}
    for nm, p in GRID.items():
        f = V.fit(D, Y, p); o[nm] = {w: pieces(s['N'], s['v'][y], s['yy'][y], V.vector(f, s['ids'], k), n4) for w, k, y in (('goals', V.BLOCKS, 'goals'), ('all', V.BLOCKS, TARGET), ('ev', V.BLOCKS[:2], TARGET), ('pp', V.BLOCKS[2:3], TARGET), ('pk', V.BLOCKS[3:], TARGET))}
    return Y, o


def baselines(D, Y):
    """Simple ratings on the same data, put in the same four slots (even strength used on special teams too)."""
    sk = M.window(D['skaters'], Y); e = M.wsum(sk[sk.situation == '5on5'], ['icetime', 'OnIce_F_xGoals', 'OnIce_A_xGoals', 'I_F_points']); h = e.icetime / 3600; o = {}
    def frame(off, dfn, pp, pk):
        return pd.DataFrame({'ev_off': off, 'ev_def': dfn, 'pp_off': pp, 'pk_def': pk, 'h_ev_off': h}).fillna(0)
    lg = e.OnIce_F_xGoals.sum() / h.sum(); k = 10; z = h * 0
    o['raw on-ice expected goals'] = frame((e.OnIce_F_xGoals + k * lg) / (h + k) - lg, lg - (e.OnIce_A_xGoals + k * lg) / (h + k), z, z)
    lp = e.I_F_points.sum() / h.sum(); o['points per 60'] = frame((e.I_F_points + k * lp) / (h + k) - lp, z, z, z)
    q = M.on_ice_matchup(D, Y, M.P); o['previous model'] = frame(q.off5, q.def5, z, z)
    return o


def test(Y):
    D = V.load(root); t = V.rows(D, Y + 1); s = V.cross(D, Y + 1); ids = t['ids']; n4 = 4 * len(ids); ev = t['st'] <= 2; X = t['X']; out = {}
    Xe = X[ev]; Ne = (Xe.T @ Xe.multiply(t['w'][ev][:, None]).tocsr()).toarray(); tx = t['V'][TARGET]; ve = Xe.T @ tx[ev]; yye = float((tx[ev] ** 2 / t['w'][ev]).sum())
    preds = {k: (V.vector(f, ids), f) for k, f in {**{k: V.fit(D, Y, p) for k, p in VERS.items()}, **baselines(D, Y)}.items()}
    ctrl = {k: preds[k][1].attrs['controls'] for k in VERS}
    # each game: home minus away expected goals, against what the ratings of those on the ice imply
    sg = np.where(t['home'] == 1, 1, -1); G = t['game'].max() + 1; gm = lambda y: np.bincount(t['game'], y * sg, G)
    ax, ag = gm(tx * ev), gm(t['V']['goals'] * ev); C = X[:, n4:]          # even strength only, so power-play time cannot help
    g = pd.DataFrame({'season': Y + 1, 'xg': ax, 'goals': ag, 'situation only': gm(C @ ctrl['full model'] * t['w'] * ev)})
    y = tx / t['w']; full = {}
    for k, (b, f) in preds.items():
        out[k] = dict(all=pieces(s['N'], s['v'][TARGET], s['yy'][TARGET], b, n4), goals=pieces(s['N'], s['v']['goals'], s['yy']['goals'], b, n4), ev=pieces(Ne, ve, yye, b, n4))
        g[k] = gm(X[:, :n4] @ b * t['w'] * ev)
    # whole prediction, rate and all, weighted by time
    wc = lambda p: np.cov(p, y, aweights=t['w'])[0, 1] / np.sqrt(np.cov(p, aweights=t['w']) * np.cov(y, aweights=t['w']))
    c = ctrl['full model']; c0 = ctrl['without shift length and minutes that night']
    full = {'manpower, score, home ice': wc(C @ c0), '+ shift length and minutes that night': wc(C @ c), '+ who is on the ice': wc(C @ c + X[:, :n4] @ preds['full model'][0])}
    return Y, out, g, full, c, ctrl['with the play before']


if __name__ == '__main__':
    t0 = time.time(); mode = sys.argv[2]
    if mode == 'tune':
        with cf.ProcessPoolExecutor(4) as ex:
            R = dict(ex.map(tune, range(2010, 2017)))
        print(pd.DataFrame({nm: {w: r(sum(R[Y][nm][w] for Y in R)) for w in ('goals', 'all', 'ev', 'pp', 'pk')} for nm in GRID}).T.round(3).to_string())
    else:
        with cf.ProcessPoolExecutor(4) as ex:
            R = {q[0]: q[1:] for q in ex.map(test, range(2018, 2026))}
        TE = range(2018, 2025); names = list(R[2018][0])
        T = pd.DataFrame({nm: {**{f'{w} 2019-25': r(sum(R[Y][0][nm][w] for Y in TE)) for w in ('all', 'ev', 'goals')}, 'all 2026': r(R[2025][0][nm]['all']),
                               'seasons full model wins': sum(r(R[Y][0]['full model']['all']) > r(R[Y][0][nm]['all']) for Y in TE)} for nm in names}).T
        print('EACH STRETCH, correlation x100 with expected goals after removing the situation'); print(T.round(3).to_string())
        G = pd.concat([R[Y][1] for Y in TE]); print('EACH GAME, home minus away, games', len(G), '(ratings for who was on the ice; no result from the season used)')
        print(pd.DataFrame({k: {'expected goals': G[k].corr(G.xg), 'goals': G[k].corr(G.goals), 'xG 2026': R[2025][1][k].corr(R[2025][1].xg)} for k in ['situation only'] + names}).T.round(3).to_string())
        lab = {'full model': 'This model', 'previous model': 'Previous model, 5-on-5 only', 'raw on-ice expected goals': 'Expected goals while on the ice, unadjusted', 'points per 60': 'Points per 60'}
        pd.DataFrame([{'rating': v, 'order': i + 1, 'r': round(G[k].corr(G.xg), 3), 'goals': round(G[k].corr(G.goals), 3)} for i, (k, v) in enumerate(lab.items())]).to_csv(root / 'output/value_test.csv', index=False)
        rng = np.random.default_rng(0); I = rng.integers(0, len(G), (1000, len(G))); g = G.xg.values
        for o in ('previous model', 'raw on-ice expected goals', 'points per 60', 'with the play before', 'with faceoff skill'):
            d = [np.corrcoef(G['full model'].values[i], g[i])[0, 1] - np.corrcoef(G[o].values[i], g[i])[0, 1] for i in I]
            print('  full model minus', o, '95%', np.percentile(d, [2.5, 97.5]).round(3))
        print('WHOLE PREDICTION, correlation with the expected-goal rate of each stretch'); print(pd.DataFrame({Y + 1: R[Y][2] for Y in R}).T.mean().round(4).to_string())
        c = R[2025][3]; print('xG per 60 effects now: manpower', dict(zip(['5v5', '4v4', '3v3', '5v4', '5v3', '4v3', '4v5', '3v5', '3v4'], (c[:9] - c[0]).round(2))))
        print('  attackers shift age <10s..60s+', (c[17:23] - c[17]).round(2), 'defenders', (c[23:29] - c[23]).round(2), 'per 10 min played', c[29:31].round(2))
        print('  play before (separate fit): offensive zone <10s, defensive <10s, offensive 10-30s, defensive 10-30s', R[2025][4][31:35].round(2))
    print('seconds', round(time.time() - t0))
