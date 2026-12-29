"""Aging: given a rating built on seasons up to Y and a player's age, how do results in season Y+1 differ from the rating?
Fitted on target seasons to 2018 and tested on 2019-20 to 2025-26. Usage: aging.py <project>
Everything is relative to the league: a player who ages like the average player on the ice has no change."""
import functools, json, sys, time
from pathlib import Path
import concurrent.futures as cf
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M

AGES = np.arange(19, 40); K = len(AGES)
PARTS = ['finish', 'pp', 'pens']
BASES = {'none': lambda a: np.zeros((len(a), 0)), 'linear': lambda a: np.c_[(a - 27) / 5],
         'quadratic': lambda a: np.c_[(a - 27) / 5, ((a - 27) / 5) ** 2],
         'hinges': lambda a: np.c_[np.minimum(a - 24, 0) / 5, np.clip(a - 24, 0, 6) / 5, np.maximum(a - 30, 0) / 5]}


@functools.lru_cache(None)
def birth():
    b = pd.read_csv(root / 'data/raw/bios.csv').drop_duplicates('playerId').set_index('playerId')
    d = pd.to_datetime(b.birthDate, errors='coerce'); more = {}                       # MoneyPuck lacks some, mostly new players; the career files have them
    for f in (root / 'data/raw/players').glob('*.json'):
        if pd.isna(d.get(int(f.stem))):
            more[int(f.stem)] = json.loads(f.read_text(encoding='utf-8')).get('birthDate')
    return pd.concat([d.dropna(), pd.to_datetime(pd.Series(more, dtype=object), errors='coerce').dropna()])


def ages(ids, season):
    """Age on 1 January of the season, in years."""
    return (pd.Timestamp(season + 1, 1, 1) - birth().reindex(ids)).dt.days / 365.25


def season_parts(D, Y):
    """Finishing, power play and penalty results in season Y alone, not pulled toward average."""
    keep = M.DECAY, M.on_ice_matchup
    M.DECAY = {0: 1.0, 1: 0.0, 2: 0.0}
    M.on_ice_matchup = lambda D, Y, p: pd.DataFrame({'off5': 0., 'def5': 0., 'F': True, 'h5': 0.}, index=pd.Index([0]))
    try:
        r = M.rate(D, Y, dict(spread=1.0, k_fin_F=1e-3, k_fin_D=1e-3, k_pp=1e-2, k_pk=1e-2, k_pen=1e-3))
    finally:
        M.DECAY, M.on_ice_matchup = keep
    r = r[r.last_season == Y]
    return r[PARTS + ['hrs']]


def one(Y):
    """Everything needed from target season Y, with ratings from seasons to Y-1."""
    D = M.load(root / 'data/clean'); R = M.rate(D, Y - 1, dict(spread=1.0)); O = M.on_ice_matchup(D, Y - 1, M.P)
    # 5-on-5: small normal equations with one column per age, so that any smooth curve can be fitted afterwards
    s = D['stints'](Y); ids = s['ids']; n = len(ids); N = s['XX']; ex = slice(2 * n, 2 * n + 8)
    pos = D['skaters'][(D['skaters'].season == Y) & (D['skaters'].situation == 'all')].set_index('playerId').F
    F = pos.reindex(ids).fillna(True).values.astype(bool); a = ages(ids, Y).values
    q = O[['off5', 'def5', 'h5']].reindex(ids); known = (q.h5 >= 15).values & ~np.isnan(a)
    c = np.clip(np.rint(np.nan_to_num(a, nan=27)), 19, 39).astype(int) - 19
    # The first two columns are the live model's prediction for everyone, exactly as compare.py scores it
    lo = O[O.h5 < 15][['off5', 'def5']].mean(); live = O[['off5', 'def5']].reindex(ids).fillna(lo)
    one_side = lambda v: np.c_[v * F, v * ~F, ~known & F, ~known & ~F,
                               np.eye(K)[c] * (known & F)[:, None], np.eye(K)[c] * (known & ~F)[:, None]].astype(float)
    To, Td = one_side(live.off5.values), one_side(live.def5.values); m = To.shape[1]
    T = np.zeros((2 * n, 2 * m)); T[:n, :m] = To; T[n:, m:] = -Td
    NT = N[:2 * n, :2 * n] @ T; XT = N[ex, :2 * n] @ T; E = np.linalg.pinv(N[ex, ex], rcond=1e-8, hermitian=True)
    A = T.T @ NT - XT.T @ E @ XT
    v = {k: T.T @ (y[:2 * n]) - XT.T @ E @ y[ex] for k, y in (('xg', s['Xy'] * D['xg_scale'][Y]), ('g', s['Xg']))}
    gg = s['gg'] - s['Xg'][ex] @ E @ s['Xg'][ex]
    # Other parts, player by player
    r = season_parts(D, Y).join(R[PARTS + ['F', 'hrs', 'games_played']], rsuffix='_was', how='inner')
    keep = M.DECAY; M.DECAY = {0: 1.0, 1: 0.0, 2: 0.0}
    try:                                          # next season on its own, sharing no games with the rating
        nxt = M.rate(M.load(root / 'data/clean'), Y, dict(spread=1.0)).raw60
    finally:
        M.DECAY = keep
    r = r[(r.hrs >= 5) & (r.games_played >= 20)]; r = r.join(R[['raw60', 'ev_share']]).join(nxt.rename('next60')); r['age'] = ages(r.index, Y); r['season'] = Y
    # Team test
    U = D['usage']; j = U[(U.season == Y) & (U.kind == 'skaters')].join(R[['raw60', 'ev_share', 'games_played', 'F']], on='playerId')
    j['raw60'] = j.raw60.fillna(R.raw60.quantile(.2)); j['age'] = ages(j.playerId, Y).values
    j['known'] = (j.games_played >= 20) & j.age.notna(); j['hrs'] = j.icetime / 3600
    t = D['teams']; t = t[(t.situation == 'all') & (t.season == Y)].set_index('team')
    j = j.join(((t.goalsFor - t.goalsAgainst) / t.games_played).rename('gd'), on='team').join(t.games_played.rename('tgp'), on='team')
    return Y, dict(A=A, v=v, gg=gg, parts=r, use=j, noage=float(np.isnan(a).mean()))


LIVE = np.zeros((1, 2 * (4 + 2 * K))); LIVE[0, [0, 1, 4 + 2 * K, 5 + 2 * K]] = 1


def basis5(name):
    """Maps the columns above to: 2 slopes, 2 newcomer terms and the age curve for each side and position."""
    B = BASES[name](AGES.astype(float)); k = B.shape[1]; S = np.zeros((4 + 2 * K, 4 + 2 * k)); S[:4, :4] = np.eye(4)
    S[4:4 + K, 4:4 + k] = B; S[4 + K:, 4 + k:] = B
    return np.kron(np.eye(2), S), k


def fit5(Q, seasons, name, y='xg'):
    """Live rating kept as it is (slope 1); newcomers get their own level while fitting, so they do not bend the curve."""
    S, k = basis5(name); A = sum(Q[t]['A'] for t in seasons); v = sum(Q[t]['v'][y] for t in seasons); h = 4 + k * 2
    b0 = LIVE @ np.eye(2 * (4 + 2 * K)); b0 = b0.ravel()
    if not k:
        return b0
    free = np.r_[2:h, h + 2:2 * h]; X = S[:, free]; G = X.T @ A @ X
    c = np.linalg.solve(G + np.eye(len(G)) * 1e-5 * np.trace(G) / len(G), X.T @ (v - A @ b0))
    out = b0 + X @ c; m = len(out) // 2; out[[2, 3, m + 2, m + 3]] = 0
    return out


def curves5(beta):
    """Off and def aging in goals per 60, by position and age."""
    m = len(beta) // 2; g = lambda s, f: beta[s * m + 4 + (0 if f else K):][:K]
    return {(p, f): g(i, f) for i, p in enumerate(('off5', 'def5')) for f in (True, False)}


def fit_parts(Q, seasons, name):
    r = pd.concat([Q[t]['parts'] for t in seasons]).dropna(subset=['age']); out = {}
    for p in PARTS:
        for f in (True, False):
            d = r[(r.F == f) & r[p].notna() & r[p + '_was'].notna()]; w = np.sqrt(d.hrs.values)
            X = np.c_[np.ones(len(d)), d[p + '_was'], BASES[name](d.age.clip(19, 39).values)]
            c = np.linalg.lstsq(X * w[:, None], d[p].values * w, rcond=None)[0]
            out[p, f] = BASES[name](AGES.astype(float)) @ c[2:]
    return out


def change(C, age, F, ev_share, detail=False):
    """Aging adjustment in goals per 60 of all ice time, before removing the league average."""
    i = np.clip(age.fillna(27).values, 19, 39); F = F.fillna(True).astype(bool).values; o = {}
    for p in ['off5', 'def5'] + PARTS:
        x = np.where(F, np.interp(i, AGES, C[p, True]), np.interp(i, AGES, C[p, False]))
        o[p] = x * (ev_share.fillna(.8).values if p in ('off5', 'def5') else 1)
    o = pd.DataFrame(o, index=age.index)
    return o if detail else o.sum(axis=1)


def team_table(Q, seasons, C):
    out = []
    for t in seasons:
        j = Q[t]['use'].copy(); d = change(C, j.age, j.F, j.ev_share)
        for f in (True, False):                                           # relative to the average at the position
            m = (j.F == f) & j.known
            d[m] -= np.average(d[m], weights=j.hrs[m])
        j['base'] = j.raw60 * j.hrs / j.tgp; j['aging'] = d.where(j.known, 0) * j.hrs / j.tgp
        s = j.groupby('team').agg(base=('base', 'sum'), aging=('aging', 'sum'), gd=('gd', 'first')).dropna()
        out.append((s - s.mean()).assign(season=t))
    return pd.concat(out)


def stint_r(Q, seasons, beta):
    q = np.array([[beta @ Q[t]['A'] @ beta, beta @ Q[t]['v']['g'], Q[t]['gg']] for t in seasons]).sum(0)
    return 100 * q[1] / np.sqrt(q[0] * q[2])


def everything():
    with cf.ProcessPoolExecutor(5) as ex:
        return dict(ex.map(one, range(2011, 2027)))


if __name__ == '__main__':
    t0 = time.time(); Q = everything(); TR, TE = list(range(2011, 2019)), list(range(2019, 2026))
    print('loaded', round(time.time() - t0), 's; share of players with no birth date', {t: round(q['noage'], 3) for t, q in Q.items()})
    print('CHOOSING THE CURVE, leaving out one training season at a time')
    for nm in BASES:
        loo = [stint_r(Q, [t], fit5(Q, [u for u in TR if u != t], nm)) for t in TR]
        # squared error against xG, the quantity fitted
        se = sum((b @ Q[t]['A'] @ b - 2 * b @ Q[t]['v']['xg']) for t in TR for b in [fit5(Q, [u for u in TR if u != t], nm)])
        print(f'  {nm:10s} goals correlation x100 {np.mean(loo):.3f}  xG error {se:.2f}')
    show = [19, 21, 23, 25, 27, 29, 31, 33, 35, 37]
    for nm in ('quadratic', 'hinges'):
        C = {**curves5(fit5(Q, TR, nm)), **fit_parts(Q, TR, nm)}; C2 = {**curves5(fit5(Q, TE, nm)), **fit_parts(Q, TE, nm)}
        for lab, X in (('fitted 2011-18', C), ('same, refitted on 2019-25', C2)):
            t = pd.DataFrame({f"{'F' if f else 'D'} {p}": X[p, f] - np.interp(27, AGES, X[p, f]) for f in (True, False) for p in ['off5', 'def5'] + PARTS}, index=AGES).loc[show]
            print(nm, lab, '(goals per 60, against age 27)'); print(t.round(3).to_string())
    print('TESTS')
    rng = np.random.default_rng(0)
    for nm in ('linear', 'quadratic', 'hinges'):
        b5 = fit5(Q, TR, nm); C = {**curves5(b5), **fit_parts(Q, TR, nm)}; b0 = fit5(Q, TR, 'none')
        print(f'{nm}: goals by stretch x100, 2019-25: without {stint_r(Q, TE, b0):.3f} with {stint_r(Q, TE, b5):.3f} |', 'better in', sum(stint_r(Q, [t], b5) > stint_r(Q, [t], b0) for t in TE), 'of 7 seasons')
        for lab, S in (('train', TR), ('TEST', TE), ('2026', [2026])):
            Z = team_table(Q, S, C); Z['both'] = Z.base * M.SPREAD + Z.aging; g = Z.gd.values
            I = rng.integers(0, len(Z), (3000, len(Z))); r = lambda x, i=slice(None): np.corrcoef(x[i], g[i])[0, 1]
            X = Z[['base', 'aging']].values; bs = np.array([np.linalg.lstsq(X[i], g[i], rcond=None)[0][1] for i in I])
            dif = np.array([r(Z.both.values, i) - r(Z.base.values, i) for i in I])
            print(f'   {lab:5s} team goal difference: without {r(Z.base.values):.3f} with {r(Z.both.values):.3f} (difference 95% {np.percentile(dif, [2.5, 97.5]).round(3)}) | weight the data puts on aging {np.linalg.lstsq(X, g, rcond=None)[0][1]:.2f} 95% {np.percentile(bs, [2.5, 97.5]).round(2)}')
            if lab == 'TEST':
                print('      by season', {t: (round(d.base.corr(d.gd), 2), round(d.both.corr(d.gd), 2)) for t, d in Z.groupby('season')})
    print('2026 so far, goals by stretch x100: without', round(stint_r(Q, [2026], fit5(Q, TR, 'none')), 3), 'with quadratic', round(stint_r(Q, [2026], fit5(Q, TR, 'quadratic')), 3))
    print('INDIVIDUAL PLAYERS, 2019-25: next season on its own, after allowing for the current rating')
    for nm in ('linear', 'quadratic', 'hinges'):
        C = {**curves5(fit5(Q, TR, nm)), **fit_parts(Q, TR, nm)}
        d = pd.concat([Q[t]['parts'] for t in TE]).dropna(subset=['age', 'next60', 'raw60']); d = d[d.hrs >= 10].reset_index()
        d['p'] = change(C, d.age, d.F, d.ev_share); g = [d.season, d.F]; d['p'] -= d.groupby(g).p.transform('mean')
        d['res'] = d.groupby(g, group_keys=False).apply(lambda x: x.next60 - np.polyval(np.polyfit(x.raw60, x.next60, 1), x.raw60), include_groups=False)
        d['q'] = pd.cut(d.p.rank(pct=True), [0, .1, .3, .7, .9, 1], labels=['bottom 10%', '10-30%', 'middle', '70-90%', 'top 10%'])
        big = d[d.q.isin(['bottom 10%', 'top 10%'])]
        print(f'{nm}: n {len(d)}, correlation {d.p.corr(d.res):.3f}, moved the projected way: all {(np.sign(d.p) == np.sign(d.res)).mean():.3f}, biggest projected changes {(np.sign(big.p) == np.sign(big.res)).mean():.3f}; every season', d.groupby('season').apply(lambda x: round(x.p.corr(x.res), 2), include_groups=False).to_dict())
        print(d.groupby('q', observed=True).agg(n=('p', 'size'), age=('age', 'mean'), projected=('p', 'mean'), actual=('res', 'mean')).round(3).to_string())
    # Curve for the published projections: quadratic (chosen on the training seasons), refitted on every full season
    al = TR + TE; C = {**curves5(fit5(Q, al, 'quadratic')), **fit_parts(Q, al, 'quadratic')}
    pd.DataFrame({f"{p}_{'F' if f else 'D'}": v for (p, f), v in C.items()}, index=pd.Index(AGES, name='age')).to_csv(root / 'output/aging_curves.csv')
    print('seconds', round(time.time() - t0))
