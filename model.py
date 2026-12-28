"""Moneyball-style NHL player value model on MoneyPuck data (credit: MoneyPuck.com).

rate(D, Y) rates every player using season Y and the two before it, never anything later.
Units are goals per 60 minutes until the final conversion to wins above replacement (WAR) per 82 games.
"""
import numpy as np
import pandas as pd

DECAY = {0: 1.0, 1: 0.6, 2: 0.35}          # weight on season Y, Y-1, Y-2
P = dict(matchup=True, spread=None,
         zones=False,                      # zone starts: tested on goals (compare.py), predicted worse, so off
         lam_match=35.0, lam_mbox=5000.0,          # matchup model penalties, in hours
         lam_player=12.0, lam_team=300.0, lam_box=5.0,   # ridge penalties, in hours of ice time
         k_fin_F=45.0, k_fin_D=70.0,       # finishing: xG of league-average shooting added
         k_pp=4.0, k_pk=16.0, k_pen=10.0,   # hours of league-average play added
         k_goalie=500.0,                   # xG faced at league-average goaltending added
         cal_F=0.458, cal_D=0.765)         # scale on the on-ice parts (from validate.py, seasons to 2018)
G_DECAY = {0: 1.0, 1: 0.8, 2: 0.65, 3: 0.5, 4: 0.4}   # goalies need a longer memory (rinks.py goalies)
BOX = ['I_F_xGoals', 'I_F_primaryAssists', 'I_F_secondaryAssists', 'I_F_shotAttempts', 'I_F_takeaways',
       'I_F_giveaways', 'I_F_hits', 'shotsBlockedByPlayer']
GOALS_PER_WIN = 6.0
SPREAD = 1.43    # ratings are too compressed by this factor on seasons to 2018 (test_gap.py); changes no ranking


def load(clean, fixed=True):
    """fixed: use xG corrected for the inflated shots just after offensive-zone faceoffs (see stints.shots_table)."""
    D = {k: pd.read_parquet(f'{clean}/{k}.parquet') for k in ('skaters', 'goalies', 'teams', 'lines', 'usage')}
    if fixed:
        from glob import glob
        x = pd.concat([pd.read_parquet(f) for f in glob(f'{clean}/xgfix_*.parquet')])
        for table, cols in (('skaters', ['I_F_xGoals', 'OnIce_F_xGoals', 'OnIce_A_xGoals']), ('goalies', ['xGoals'])):
            w = x[x.col.isin(cols)].pivot_table(index=['playerId', 'season', 'situation'], columns='col', values='fix', aggfunc='sum')
            t = D[table]; add = w.reindex(pd.MultiIndex.from_frame(t[['playerId', 'season', 'situation']])).fillna(0)
            for c in cols:
                t[c] = t[c] + add[c].values
    D['Xy'] = 'Xy' if fixed else 'Xy_raw'
    D['skaters']['F'] = D['skaters'].position != 'D'
    # Put xG on the same scale as goals within each season
    a = D['skaters'][D['skaters'].situation == 'all'].groupby('season')[['I_F_goals', 'I_F_xGoals']].sum()
    D['xg_scale'] = (a.I_F_goals / a.I_F_xGoals)
    cache = {}
    D['stints'] = lambda y: cache.setdefault(y, dict(np.load(f'{clean}/stint_{y}.npz')))
    return D


def window(df, Y, decay=None):
    decay = decay or DECAY
    d = df[df.season.between(Y - len(decay) + 1, Y)].copy()
    d['w'] = (Y - d.season).map(decay)
    return d


def wsum(d, cols):
    return d[cols].mul(d.w, axis=0).groupby(d.playerId).sum()


def _design(D, Y, fwd):
    """Cross-products for the ridge. They do not depend on the penalties, so they are cached."""
    cache = D.setdefault('_design', {})
    if (Y, fwd) in cache:
        return cache[Y, fwd]
    L = window(D['lines'], Y)
    L = L[(L.position == ('line' if fwd else 'pairing')) & (L.icetime > 0)]
    sk = window(D['skaters'], Y)
    sk = sk[(sk.situation == '5on5') & (sk.F == fwd)]
    box = wsum(sk, BOX + ['icetime'])
    hrs = box.pop('icetime') / 3600
    mean = box.sum() / hrs.sum()
    rates = (box + 5 * mean).div(hrs + 5, axis=0)
    Z = (rates - mean) / rates.std()
    ids = Z.index
    slots = ['p0', 'p1', 'p2'][:3 if fwd else 2]
    L = L[np.logical_and.reduce([L[s].isin(ids) for s in slots])]
    h = L.icetime.values / 3600
    w = h * L.w.values
    teams, tcode = np.unique(L.team + L.season.astype(str), return_inverse=True)
    n, m, b = len(ids), len(teams), len(BOX)
    X = np.zeros((len(L), n + m + b), dtype=np.float32)
    r = np.arange(len(L))
    for s in slots:
        j = ids.get_indexer(L[s])
        X[r, j] += 1
        X[:, n + m:] += Z.values[j]
    X[r, n + tcode] = 1
    XtW = X.T * w.astype(np.float32)
    ys = []
    scale = L.season.map(D['xg_scale']).values
    for c in ('For', 'Against'):
        y = L[f'scoreVenueAdjustedxGoals{c}'].values * scale / h
        mu = pd.Series(y * h).groupby(L.season.values).sum() / pd.Series(h).groupby(L.season.values).sum()
        ys.append(y - L.season.map(mu).values)
    cache[Y, fwd] = ((XtW @ X).astype(np.float64), (XtW @ np.array(ys).T).astype(np.float64), Z, n, m, b)
    return cache[Y, fwd]


def on_ice(D, Y, fwd, p):
    """Ridge on line/pairing results: line rate = box-score part + player effects + team-season effect."""
    XX, Xy, Z, n, m, b = _design(D, Y, fwd)
    lam = np.r_[np.full(n, p['lam_player']), np.full(m, p['lam_team']), np.full(b, p['lam_box'])]
    sol = np.linalg.solve(XX + np.diag(lam), Xy)
    eff = sol[:n] + Z.values @ sol[n + m:]
    res = pd.DataFrame({'off5': eff[:, 0], 'def5': -eff[:, 1]}, index=Z.index)
    return res, pd.DataFrame(sol[n + m:], index=BOX, columns=['xGF', 'xGA'])


def _matchup_design(D, Y, zones=True):
    """Season cross-products from stints.py, summed over the window with the season weights."""
    cache = D.setdefault('_mdesign', {})
    if (Y, zones) in cache:
        return cache[Y, zones]
    S = {y: D['stints'](y) for y in range(max(Y - 2, 2009), Y + 1)}
    ne = 12 if zones else 8                       # the last four columns are zone starts
    ids = np.unique(np.concatenate([s['ids'] for s in S.values()]))
    n, e = len(ids), ne * len(S)
    N = np.zeros((2 * n + e, 2 * n + e)); v = np.zeros(2 * n + e)
    for k, (y, s) in enumerate(S.items()):
        j = np.searchsorted(ids, s['ids'])
        ix = np.r_[j, n + j, 2 * n + ne * k + np.arange(ne)]
        w, m = DECAY[Y - y], len(ix)
        N[np.ix_(ix, ix)] += w * s['XX'][:m, :m]; v[ix] += w * s[D['Xy']][:m] * D['xg_scale'][y]
    sk = window(D['skaters'], Y); sk = sk[(sk.situation == '5on5') & sk.playerId.isin(ids)]
    fwd = sk.sort_values('season').groupby('playerId').F.last().reindex(ids).fillna(True).values.astype(bool)
    box = wsum(sk, BOX + ['icetime']).reindex(ids).fillna(0); hrs = box.pop('icetime') / 3600
    Z = np.zeros((n, 2 * len(BOX) + 1))
    for c, m in enumerate((fwd, ~fwd)):
        mean = box[m].sum() / hrs[m].sum(); r = (box[m] + 5 * mean).div(hrs[m] + 5, axis=0)
        Z[np.ix_(m, np.arange(len(BOX)) + c * len(BOX))] = (r - mean) / r.std()
    Z[:, -1] = np.where(fwd, -.5, .5)
    cache[Y, zones] = (N, v, Z, ids, fwd, n, e)
    return cache[Y, zones]


def on_ice_matchup(D, Y, p, opponents=True):
    """All ten skaters rated at once: attackers' offense minus defenders' defense, given score and home ice.
    A player's rating = what their box score implies + their own deviation, shrunk toward zero."""
    N, v, Z, ids, fwd, n, e = _matchup_design(D, Y, p['zones'])
    if not opponents:
        N = N.copy(); N[:n, n:2 * n] = 0; N[n:2 * n, :n] = 0
    b = Z.shape[1]
    A = np.zeros((2 * n + 2 * b + e,) * 2)
    P = {'o': (slice(0, n), slice(0, n)), 'd': (slice(n, 2 * n), slice(n, 2 * n))}
    T = np.zeros((2 * n + e, 2 * b)); T[:n, :b] = Z; T[n:2 * n, b:] = Z
    NT = N @ T
    i0, i1, i2 = np.arange(2 * n), 2 * n + np.arange(2 * b), 2 * n + 2 * b + np.arange(e)
    A[np.ix_(i0, i0)] = N[:2 * n, :2 * n]; A[np.ix_(i2, i2)] = N[2 * n:, 2 * n:]
    A[np.ix_(i0, i2)] = N[:2 * n, 2 * n:]; A[np.ix_(i2, i0)] = N[2 * n:, :2 * n]
    A[np.ix_(i0, i1)] = NT[:2 * n]; A[np.ix_(i1, i0)] = NT[:2 * n].T
    A[np.ix_(i2, i1)] = NT[2 * n:]; A[np.ix_(i1, i2)] = NT[2 * n:].T
    A[np.ix_(i1, i1)] = T.T @ NT
    rhs = np.r_[v[:2 * n], T.T @ v, v[2 * n:]]
    A[np.diag_indices_from(A)] += np.r_[np.full(2 * n, p['lam_match']), np.full(2 * b, p['lam_mbox']), np.full(e, 1e-3)]
    sol = np.linalg.solve(A, rhs)
    off = sol[:n] + Z @ sol[i1[:b]]; dfn = sol[n:2 * n] + Z @ sol[i1[b:]]
    h = np.diag(N)[:n]
    off -= np.average(off, weights=h); dfn -= np.average(dfn, weights=h)
    # Who they faced and played with: ice-time-weighted average rating of opponents (and of teammates), times 5 and 4 skaters
    C = N[:n, n:2 * n]; net = off - dfn
    W = N[:n, :n] - np.diag(h)
    res = pd.DataFrame({'off5': off, 'def5': -dfn, 'opp': C @ net / np.maximum(C.sum(1), 1e-9) * 5,
                        'mates': W @ net / np.maximum(W.sum(1), 1e-9) * 4, 'F': fwd, 'h5': h}, index=ids)
    if p['zones']:                                # share of their zone-start time that began in the offensive zone
        x = N[:n, 2 * n:].reshape(n, -1, 12).sum(1)
        res['oz'] = (x[:, 8] + x[:, 10]) / np.maximum(x[:, 8:].sum(1), 1e-9)
        res.attrs['zone_effects'] = sol[i2].reshape(-1, 12)[:, 8:]
    return res


def rate(D, Y, p=None):
    p = {**P, **(p or {})}
    sk = window(D['skaters'], Y)
    scale = sk.season.map(D['xg_scale'])
    for c in ('I_F_xGoals', 'OnIce_F_xGoals', 'OnIce_A_xGoals'):
        sk[c] = sk[c] * scale
    S = {s: sk[sk.situation == s] for s in ('all', '5on5', '5on4', '4on5')}
    last = S['all'].sort_values('season').groupby('playerId').last()
    info = last[['name', 'team', 'position', 'F', 'season']].rename(columns={'season': 'last_season'})
    allw = wsum(S['all'], ['icetime', 'games_played', 'I_F_goals', 'I_F_xGoals', 'penalties', 'penaltiesDrawn'])
    R = info.join(allw)
    R['hrs'] = R.icetime / 3600
    R['toi_gp'] = R.icetime / R.games_played / 60

    if p['matchup']:
        R = R.join(on_ice_matchup(D, Y, p).drop(columns=['F', 'h5']))
    else:                                       # first version: lines and pairs only, no opponents
        f, d = on_ice(D, Y, True, p)[0], on_ice(D, Y, False, p)[0]
        f = f[f.index.isin(R.index[R.F])]; d = d[d.index.isin(R.index[~R.F])]
        R = R.join(pd.concat([f * p['cal_F'], d * p['cal_D']]))
    R[['off5', 'def5']] = R[['off5', 'def5']].fillna(0)
    ev = wsum(S['5on5'], ['icetime']).icetime / 3600
    R['ev_share'] = (ev / R.hrs).clip(0, 1)
    R['off5'] *= R.ev_share; R['def5'] *= R.ev_share

    # Finishing: goals above expected, pulled toward average
    k = np.where(R.F, p['k_fin_F'], p['k_fin_D'])
    R['finish'] = (R.I_F_goals - R.I_F_xGoals) / (R.I_F_xGoals + k) * R.I_F_xGoals / R.hrs

    # Power play: unit rate above a typical second unit, split by share of the unit's scoring
    pp = wsum(S['5on4'], ['icetime', 'OnIce_F_xGoals', 'OnIce_F_goals', 'I_F_goals', 'I_F_primaryAssists', 'I_F_secondaryAssists'])
    h = pp.icetime / 3600; h = h[h > 0]; pp = pp.loc[h.index]
    lg = pp.OnIce_F_xGoals.sum() / h.sum()
    unit = (pp.OnIce_F_xGoals + p['k_pp'] * lg) / (h + p['k_pp'])
    team_rank = h.groupby(R.team.reindex(h.index)).rank(ascending=False)
    base = np.average(unit[team_rank.between(6, 12)], weights=h[team_rank.between(6, 12)])
    pts = pp.I_F_goals + pp.I_F_primaryAssists + 0.5 * pp.I_F_secondaryAssists
    lgshare = pts.sum() / pp.OnIce_F_goals.sum()
    share = (pts + 10 * lgshare) / (pp.OnIce_F_goals + 10)
    share *= 0.2 / lgshare
    R['pp'] = ((unit - base) * share * h / R.hrs).reindex(R.index).fillna(0)

    # Penalty kill: unit rate below league average, shared by four killers
    pk = wsum(S['4on5'], ['icetime', 'OnIce_A_xGoals'])
    h = pk.icetime / 3600; h = h[h > 0]; pk = pk.loc[h.index]
    lg = pk.OnIce_A_xGoals.sum() / h.sum()
    R['pk'] = ((lg - (pk.OnIce_A_xGoals + p['k_pk'] * lg) / (h + p['k_pk'])) / 4 * h / R.hrs).reindex(R.index).fillna(0)

    # Penalties drawn minus taken, at the net goal value of a penalty
    pen = S['5on4'].I_F_goals.mul(S['5on4'].w).sum() - S['4on5'].I_F_goals.mul(S['4on5'].w).sum()
    val = pen / (R.penalties.sum())
    net = R.penaltiesDrawn - R.penalties
    R['pens'] = val * (net / (R.hrs + p['k_pen'])
                       - (net.groupby(R.F).transform('sum') / R.hrs.groupby(R.F).transform('sum')) * R.hrs / (R.hrs + p['k_pen']))

    parts = ['off5', 'def5', 'finish', 'pp', 'pk', 'pens']
    R[parts] *= (SPREAD if p['matchup'] else 1.38) if p['spread'] is None else p['spread']
    R['raw60'] = R[parts].sum(axis=1)
    # Replacement level: players past the top 13 F / 7 D per team by ice time in season Y
    cur = D['skaters'][(D['skaters'].season == Y) & (D['skaters'].situation == 'all')].set_index('playerId')
    nt = cur.team.nunique()
    R['repl60'] = np.nan
    for fwd, k in ((True, 13), (False, 7)):
        t = cur[cur.F == fwd].icetime.sort_values(ascending=False)
        fringe = t.index[k * nt:].intersection(R.index)
        r = np.average(R.loc[fringe, 'raw60'], weights=t[fringe])
        R.loc[R.F == fwd, 'repl60'] = r
    R['gar60'] = R.raw60 - R.repl60
    hr82 = R.toi_gp * 82 / 60
    for c in parts:
        R[c + '_82'] = R[c] * hr82
    R['gar82'] = R.gar60 * hr82
    R['war82'] = R.gar82 / GOALS_PER_WIN
    return R


VISIBLE = ['g_gp', 'a_gp', 'toi_gp', 'pim_gp']


def add_box_score_price(D, R, Y, min_gp=20):
    """What a player's box score alone says they are worth: WAR regressed on goals, assists, ice time and
    penalty minutes per game, by position. gap = model value minus that. This stands in for price; it is not salary."""
    sk = window(D['skaters'], Y); a = wsum(sk[sk.situation == 'all'], ['games_played', 'I_F_goals', 'I_F_primaryAssists', 'I_F_secondaryAssists', 'penalityMinutes'])
    R = R.copy()
    R['g_gp'] = a.I_F_goals / a.games_played
    R['a_gp'] = (a.I_F_primaryAssists + a.I_F_secondaryAssists) / a.games_played
    R['pim_gp'] = a.penalityMinutes / a.games_played
    R['box82'] = np.nan
    for fwd in (True, False):
        m = R.F == fwd; fit = R[m & (R.games_played >= min_gp)]
        X = np.c_[np.ones(len(fit)), fit[VISIBLE]]; w = np.sqrt(fit.games_played.values)
        c, *_ = np.linalg.lstsq(X * w[:, None], fit.war82.values * w, rcond=None)
        R.loc[m, 'box82'] = np.c_[np.ones(m.sum()), R.loc[m, VISIBLE]] @ c
    R['gap82'] = R.war82 - R.box82
    return R


def rate_goalies(D, Y, p=None):
    p = {**P, **(p or {})}
    g = window(D['goalies'][D['goalies'].situation == 'all'], Y, p.get('g_decay', G_DECAY)).copy()
    if D.get('g_rink') is not None:                # expected goals corrected for buildings that record more (rinks.py)
        g['xGoals'] = g.xGoals * D['g_rink'].reindex(pd.MultiIndex.from_frame(g[['playerId', 'season']])).fillna(1).values
    s = g.groupby('season')[['goals', 'xGoals']].sum()
    g['xg'] = g.xGoals * g.season.map(s.goals / s.xGoals)
    G = wsum(g, ['icetime', 'games_played', 'goals', 'xg'])
    G = g.sort_values('season').groupby('playerId').last()[['name', 'team', 'season']].rename(columns={'season': 'last_season'}).join(G)
    G['hrs'] = G.icetime / 3600
    G['gsax60_raw'] = (G.xg - G.goals) / G.hrs
    lgxg = G.xg.sum() / G.hrs.sum()
    G['gsax60'] = (G.xg - G.goals) / (G.xg + p['k_goalie']) * lgxg
    cur = D['goalies'][(D['goalies'].season == Y) & (D['goalies'].situation == 'all')].set_index('playerId')
    t = cur.icetime.sort_values(ascending=False)
    fringe = t.index[2 * cur.team.nunique():]
    r = np.average(G.loc[fringe, 'gsax60'], weights=t[fringe])
    G['gar60'] = G.gsax60 - r
    G['war50'] = G.gar60 * 50 / GOALS_PER_WIN
    return G


# Share of the finishing rating that counts in Value. Finishing rated on earlier seasons was worth .71 (standard error .20) goals per
# goal claimed, on top of the rest of Value, in 17,306 games from 2012-13 to 2026-27 (test_finishing.py)
FINISH = .7


def finishing(D, Y):
    """Goals per hour from shooting better than the chances, as counted in Value; average at the position = 0."""
    f = rate(D, Y, dict(spread=1.0)).finish; k = D['skaters']; k = k[(k.season == Y) & (k.situation == 'all')].drop_duplicates('playerId').set_index('playerId')
    k = k[k.index.isin(f.index[f.notna()])]; g = k.F.astype(bool); v = f.reindex(k.index); mean = (v * k.icetime).groupby(g).sum() / k.icetime.groupby(g).sum()
    F = D['skaters'].groupby('playerId').F.last().reindex(f.index).fillna(True).astype(bool); return FINISH * (f.fillna(0) - F.map(mean))
