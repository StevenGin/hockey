"""Player projections. Usage: project.py <project> history [season ...] | test | live
history: each player's value in every past season, and how fast ratings fade over one to five years.
test:    games, goals, assists and the other counting stats, for the rest of a season and one to five years out, against repeating last season.
live:    the rest of this season, the next five, value and a fair share of the salary cap for each year.
Settings are chosen on seasons to 2018-19 and checked on 2019-20 to 2025-26."""
import sys, time, json
from pathlib import Path
root = Path(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else ''; ONLY = [int(y) for y in sys.argv[3:]]; sys.path.insert(0, str(root)); sys.argv[2:] = ['x']
import concurrent.futures as cf
import numpy as np, pandas as pd
import model as M, value as V, aging as A, lineup as L
OUT = root / 'data/clean'; NOW = 2026; LEN = {2012: 48, 2019: 70, 2020: 56, 2026: 84}
STATS = ['g', 'a', 'sog', 'hit', 'blk', 'pim', 'ppp']; CAP = {2026: 104.0, 2027: 113.5}; GROW = 1.05; MINPAY = .85      # $ millions; 2027-28 is the league's own projection, later years assume 5% growth
for y in range(2028, 2033):
    CAP[y] = CAP[y - 1] * GROW


def seasons(cut=None):
    """One row per player and season (and, for the midseason test, only games up to or after a date)."""
    o = []
    for T in range(2009, NOW + 1):
        s = pd.read_parquet(root / f'data/raw/box/skater_box_{T + 1}.parquet'); s = s[s.game_id // 10000 % 100 == 2]; m = s.toi.str.split(':', expand=True).astype(float); s['toi'] = m[0] + m[1] / 60
        s = s.rename(columns={'player_id': 'playerId', 'goals': 'g', 'assists': 'a', 'shots_on_goal': 'sog', 'hits': 'hit', 'blocked_shots': 'blk'}).assign(gp=1, season=T, date=pd.to_datetime(s.game_date)); o.append(s[['playerId', 'season', 'date', 'gp', 'g', 'a', 'sog', 'hit', 'blk', 'pim', 'toi', 'position', 'team_abbrev', 'power_play_goals']])
    return pd.concat(o, ignore_index=True)


def yearly(s):
    y = s.groupby(['playerId', 'season'])[['gp', 'g', 'a', 'sog', 'hit', 'blk', 'pim', 'toi']].sum().reset_index(); y['D'] = y.playerId.map(s.groupby('playerId').position.last()) == 'D'
    k = pd.read_parquet(OUT / 'skaters.parquet', columns=['playerId', 'season', 'situation', 'I_F_points', 'I_F_xGoals', 'I_F_goals', 'games_played']); p = k[k.situation == '5on4'].set_index(['playerId', 'season']); a = k[k.situation == 'all'].set_index(['playerId', 'season']); sc = a.I_F_goals.groupby(level=1).sum() / a.I_F_xGoals.groupby(level=1).sum(); i = pd.MultiIndex.from_frame(y[['playerId', 'season']])
    per = lambda q: (q / a.games_played.reindex(q.index)).reindex(i).fillna(0).values * y.gp.values
    y['ppp'] = per(p.I_F_points); y['xg'] = per(a.I_F_xGoals) * y.season.map(sc).fillna(1).values; return y


def rates(y, T, stat, w, k, mix=0.):
    """Per-game rate after season T: recent seasons counted more, pulled toward the average at the position."""
    q = y[(y.season <= T) & (y.season > T - 5)]; d = w ** (T - q.season.values); v = q[stat].values if not mix else (1 - mix) * q.g.values + mix * q.xg.values; f = pd.DataFrame({'playerId': q.playerId.values, 'D': q.D.values, 's': d * v, 'n': d * q.gp.values}).groupby(['playerId', 'D'], as_index=False).sum(); mu = f.groupby('D')[['s', 'n']].transform('sum'); low = .7 * mu.s / mu.n; return pd.Series(((f.s + k * low) / (f.n + k)).values, f.playerId)


def rating(T, memo={}):
    """Value per 82 after season T, pulled toward zero after few games."""
    if not memo:
        q = pd.read_parquet(OUT / 'value_history.parquet').drop_duplicates(['playerId', 'season']); q['v'] = q.value * 82 / (q.gp + 10); memo.update({t: g.set_index('playerId').v for t, g in q.groupby('season')})
    return memo.get(T, pd.Series(dtype=float))


def chance(X, b): return 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))


def likely(X, t):
    """Logistic fit for shares between 0 and 1."""
    from scipy.optimize import minimize
    f = lambda b: (np.logaddexp(0, X @ b).sum() - t @ (X @ b) + .05 * (b[1:] ** 2).sum(), X.T @ (chance(X, b) - t) + np.r_[0, .1 * b[1:]]); return minimize(f, np.zeros(X.shape[1]), jac=True, method='L-BFGS-B').x


def state(y, T, cfg):
    q = y[y.season == T].set_index('playerId'); P = pd.DataFrame({s: rates(y, T, s, *cfg[s]) for s in STATS}); L = lambda t: y[y.season == t].set_index('playerId').gp.reindex(P.index).fillna(0) / LEN.get(t, 82); P['s0'], P['s1'], P['s2'] = L(T), L(T - 1), L(T - 2); P['toi'] = rates(y, T, 'toi', .5, 5); P['D'] = y.groupby('playerId').D.last().reindex(P.index); P['age'] = A.ages(P.index, T).fillna(27).values; P['v'] = rating(T).reindex(P.index).fillna(-2)
    return P[P.s0 > 0]


def design(P, s):
    a = (P.age - 27) / 5; one = np.ones(len(P)); return np.c_[one, P[s], a, a ** 2, P[s] * a, P[s] * a ** 2]


def design_gp(P):
    a = (P.age - 27) / 5; pts = P.g + P.a; return np.c_[np.ones(len(P)), P.s0, P.s1, P.s2, a, a ** 2, P.toi / 20, pts, P.D, P.s0 * a, P.toi / 20 * a, np.maximum(P.age - 33, 0) / 5, P.v / 5, P.v / 5 * a, P.v / 5 * np.maximum(P.age - 33, 0) / 5]


def solve(X, y, w):
    r = np.sqrt(w)[:, None]; return np.linalg.lstsq(np.r_[X * r, 1e-2 * np.eye(X.shape[1])], np.r_[y * r[:, 0], np.zeros(X.shape[1])], rcond=None)[0]


def rows(y, cfg, h, Ts):
    o = []
    for T in Ts:
        if T + h > NOW - 1:
            continue
        P = state(y, T, cfg); n = y[y.season == T + h].set_index('playerId').reindex(P.index); P['gp_t'] = (n.gp.fillna(0) / LEN.get(T + h, 82)).clip(0, 1); P['n'] = n.gp.fillna(0)
        for s in STATS:
            P[s + '_t'] = n[s].fillna(0); P[s + '_last'] = y[y.season == T].set_index('playerId')[s].reindex(P.index) / LEN.get(T, 82) * LEN.get(T + h, 82)
        o.append(P.assign(T=T, len=LEN.get(T + h, 82)))
    return pd.concat(o)


def fitall(R):
    c = {s: solve(design(R[R.n > 0], s), (R[s + '_t'] / R.n)[R.n > 0].values, R.n[R.n > 0].values) for s in STATS}; X = design_gp(R); c['gp'] = likely(X, R.gp_t.values); c['in'] = likely(X, (R.n > 0).values.astype(float)); return c          # share of games, and any games at all


def use(P, c):
    o = pd.DataFrame({s: np.maximum(design(P, s) @ c[s], 0) for s in STATS}, index=P.index); X = design_gp(P); o['share'] = np.minimum(chance(X, c['gp']), .98); o['stay'] = np.maximum(chance(X, c['in']), o.share); return o


def pick(y):
    """Memory and pull for each stat, chosen on targets to 2018-19 (rate next season, weighted by games)."""
    cfg = {}
    for s in STATS:
        best = None
        for w in (.3, .45, .6, .8):
            for k in (5, 15, 30, 60):
                for mix in ((0., .3, .6, 1.) if s == 'g' else (0.,)):
                    e = n = 0
                    for T in range(2011, 2018):
                        p = rates(y, T, s, w, k, mix); q = y[y.season == T + 1].set_index('playerId'); p = p.reindex(q.index).dropna(); q = q.loc[p.index]; X = np.c_[np.ones(len(p)), p]; r = (q[s] / q.gp).values; b = solve(X, r, q.gp.values); e += (q.gp * (r - X @ b) ** 2).sum(); n += q.gp.sum()
                    if best is None or e / n < best[0]:
                        best = (e / n, (w, k, mix))
        cfg[s] = best[1]
    return cfg


def test():
    s = seasons(); y = yearly(s); cfg = pick(y); print('memory, games of average, share of expected goals:', cfg); out = {}
    for h in range(1, 6):
        tr, te = rows(y, cfg, h, range(2011, 2019 - h)), rows(y, cfg, h, range(2019 - h, 2026 - h)); p = use(te, fitall(tr)); pts, real, last = (p.g + p.a) * p.share * te.len, te.g_t + te.a_t, te.g_last + te.a_last; m = te.s0 > .3; q = m & (te.n > 0)
        out[h] = {'players': int(m.sum()), 'points r': np.corrcoef(pts[m], real[m])[0, 1], 'points r, repeat last': np.corrcoef(last[m], real[m])[0, 1], 'typical miss': np.mean(abs(pts - real)[m]), 'typical miss, repeat last': np.mean(abs(last - real)[m]), 'per game r': np.corrcoef((p.g + p.a)[q], (real / te.n)[q])[0, 1], 'games r': np.corrcoef(p.share[m], te.gp_t[m])[0, 1], 'bias': np.mean((pts - real)[m]), **{s2 + ' r': np.corrcoef((p[s2] * p.share)[m], te[s2 + '_t'][m] / te.len[m])[0, 1] for s2 in STATS}}
        if h == 1:
            lab = pd.cut(pts[m], [-1, 10, 25, 40, 60, 80, 200]); print(pd.DataFrame({'said': pts[m], 'real': real[m], 'miss': abs(pts - real)[m]}).groupby(lab).agg(['mean']).round(1).assign(n=pts[m].groupby(lab).size()).to_string())
    print(pd.DataFrame(out).T.round(3).to_string())
    # rest of the season from the midpoint: the rate as known then, and the games each player then played
    r = []
    for T in range(2012, 2026):
        z = s[s.season == T]; cut = z.date.sort_values().iloc[len(z) // 2]; a = yearly(pd.concat([s[s.season < T], z[z.date <= cut]])); P = state(a, T, cfg); b = yearly(z[z.date > cut]).set_index('playerId').reindex(P.index).fillna(0); f = pd.DataFrame({'T': T, 'p': P.g + P.a, 'now': a[a.season == T].set_index('playerId').eval('(g+a)/gp').reindex(P.index), 'gp0': a[a.season == T].set_index('playerId').gp.reindex(P.index), 'gp': b.gp, 'pts': b.g + b.a}); r.append(f)
    r = pd.concat(r); r = r[(r.gp0 >= 10) & (r.gp >= 10)]; te = r[r['T'] >= 2019]; mid = {'rate r': np.corrcoef(te.p, te.pts / te.gp)[0, 1], 'rate r, season so far': np.corrcoef(te.now, te.pts / te.gp)[0, 1], 'miss': np.mean(abs(te.p * te.gp - te.pts)), 'miss, season so far': np.mean(abs(te.now * te.gp - te.pts)), 'n': len(te)}; print('rest of season', {k: round(float(v), 3) for k, v in mid.items()})
    json.dump({'cfg': cfg, 'years': {str(h): {k: float(v) for k, v in q.items()} for h, q in out.items()}, 'rest': {k: float(v) for k, v in mid.items()}}, open(root / 'output/project_test.json', 'w'))


def hist(Y, fading=True):
    from teams import penalties
    from test_value import pieces
    D = V.load(root); f = V.fit(D, Y); s = V.cross(D, Y); ids = s['ids']; n = len(ids); h = np.diag(s['N'])[:4 * n].reshape(4, n); b = V.vector(f, ids).reshape(4, -1) * np.array([1, -1, 1, -1])[:, None]; k = D['skaters'][(D['skaters'].season == Y) & (D['skaters'].situation == 'all')].set_index('playerId'); F = k.F.reindex(ids).fillna(True).values.astype(bool); gp = k.games_played.reindex(ids).values
    for i, j in enumerate((0, 1, 2, 3)):
        hh = h[(0, 1, 2, 3)[i]]
        for g in (F, ~F):
            b[i][g] -= (b[i][g] * hh[g]).sum() / max(hh[g].sum(), 1e-9)
    p = penalties(D, Y).reindex(ids).fillna(0).values * k.icetime.reindex(ids).values / 3600; o = pd.DataFrame({'playerId': ids, 'season': Y, 'gp': gp, 'toi': k.icetime.reindex(ids).values / 60 / gp, 'offense': b[0] * h[0], 'defense': b[1] * h[1], 'special': b[2] * h[2] + b[3] * h[3], 'penalties': p, 'finishing': M.finishing(D, Y).reindex(ids).fillna(0).values * k.icetime.reindex(ids).values / 3600, 'team': k.team.reindex(ids).values}); o['value'] = o[['offense', 'defense', 'special', 'penalties', 'finishing']].sum(axis=1); fade = {}
    for t in range(1, 6):
        if fading and Y + t <= NOW - 1 and Y >= 2011:
            c = V.cross(D, Y + t); fade[t] = pieces(c['N'], c['v']['flurry'], c['yy']['flurry'], V.vector(f, c['ids']), 4 * len(c['ids'])); D['_cross'].pop((Y + t, 'none'))
    return o, fade


def history():
    f = OUT / 'value_history.parquet'
    if ONLY:                                                 # how ratings fade comes from finished seasons and stays as it is
        old = pd.read_parquet(f)
        with cf.ProcessPoolExecutor(min(5, len(ONLY))) as ex:
            new = [o for o, _ in ex.map(hist, ONLY, [False] * len(ONLY))]
        pd.concat([old[~old.season.isin(ONLY)], *new]).to_parquet(f); return
    with cf.ProcessPoolExecutor(5) as ex:
        R = list(ex.map(hist, range(2010, NOW + 1)))
    pd.concat([o for o, _ in R]).to_parquet(OUT / 'value_history.parquet'); s = {t: sum(f[t] for _, f in R if t in f) for t in range(1, 6)}; sl = {t: q[1] / q[0] for t, q in s.items()}; print('how much of a rating gap is left after 1-5 years', {t: round(v, 3) for t, v in sl.items()}, '| correlation x100', {t: round(100 * q[1] / np.sqrt(q[0] * q[2]), 2) for t, q in s.items()}); json.dump({str(t): float(v) for t, v in sl.items()}, open(root / 'output/fade.json', 'w'))


def injured():
    """Names on the latest injury report, with the expected return where given."""
    i = pd.read_parquet(root / 'data/raw/box/injuries_2027.parquet'); i = i[i.as_of_date == i.as_of_date.max()].sort_values('injury_date').drop_duplicates('athlete_display_name', keep='last'); import unicodedata as U; key = lambda s: ''.join(c for c in U.normalize('NFD', str(s)) if not U.combining(c)).lower().replace('.', '').replace('-', ' ')
    return {key(r.athlete_display_name): (r.status, r.detail_type if isinstance(r.detail_type, str) else None, r.detail_return_date if isinstance(r.detail_return_date, str) else None) for r in i.itertuples()}, key


def live():
    s = seasons(); y = yearly(s); T = NOW; J = json.load(open(root / 'output/project_test.json')); cfg = {k: tuple(v) for k, v in J['cfg'].items()}; fade = {int(k): v for k, v in json.load(open(root / 'output/fade.json')).items()}
    R = pd.read_csv(root / 'output/value_skaters.csv', index_col='playerId'); P = state(y, T, cfg); P = P[P.index.isin(R.index)]; games = pd.read_csv(root / 'output/games.csv', parse_dates=['date']); fut = games[~games.done]; inj, key = injured(); last = s[s.season == T].sort_values('date').groupby('playerId').team_abbrev.last()
    now = y[y.season == T].set_index('playerId').reindex(P.index); gone = pd.concat([games[games.done].home, games[games.done].away]).value_counts(); P['s0'] = (now.gp / last.reindex(P.index).map(gone)).clip(0, 1)      # share of the team's games so far
    c = {h: fitall(rows(y, cfg, h, range(2011, NOW))) for h in range(1, 6)}; ros = pd.DataFrame(index=P.index); team = last.reindex(P.index); rec = s[s.season == T].copy(); rec['tn'] = rec.team_abbrev; tg = {t: np.sort(pd.concat([games[(games.home == t) & games.done].date, games[(games.away == t) & games.done].date]).values) for t in gone.index}
    recent = rec.groupby('playerId').date.apply(lambda d: np.asarray(d.values)); share = pd.Series({p: np.isin(tg[team[p]][-15:], recent[p]).mean() for p in P.index}); nm = R.name.reindex(P.index).map(key); st = nm.map(inj); left = {t: pd.concat([fut[fut.home == t].date, fut[fut.away == t].date]).sort_values().values for t in gone.index}
    G = []
    for p in P.index:
        d = left[team[p]]; q = st[p]; sh = .75 * max(share[p], P.s0[p] if isinstance(q, tuple) else 0) + .25 * P.s0[p]; back = q[2] if isinstance(q, tuple) else None
        if isinstance(q, tuple) and q[0] != 'Day-To-Day':
            d = d[d > np.datetime64(back) + np.timedelta64(L.LATE, 'D')] if back else d[14:]          # return dates run early (lineup.py)
        G.append(min(sh, .97) * len(d))
    ros['gp'] = G
    for k in STATS:
        ros[k] = P[k] * ros.gp
    out = {}; val = R.value.reindex(P.index); ag = A.ages(P.index, T); evh = R.evh.reindex(P.index) / R.gp.reindex(P.index) * 82; F = (R.position.reindex(P.index) != 'D').values; keep_ = json.load(open(root / 'output/growth.json')); q = R.reindex(P.index); even, special = (q[c_].sum(axis=1).values for c_ in (['off82', 'def82', 'penv', 'finishing'], ['ppv', 'pkv'])); yr = {}; P['v'] = (R.value * R.gp / (R.gp + 10)).reindex(P.index); path = pd.read_csv(OUT / '_trajectory.csv', index_col='playerId').reindex(P.index).fillna(0)
    k = R.assign(tot=R.value, tm=R.minutes / R.gp * R.gp); rp = {g: k[(k.position == 'D') == g].sort_values('minutes', ascending=False).iloc[n:].query('gp>=5').pipe(lambda q: np.average(q.tot, weights=q.minutes)) for g, n in ((False, 12 * 32), (True, 6 * 32))}; print('freely available player, forward and defense, expected goals per 82:', rp); low = np.where(F, rp[False], rp[True])
    for h in range(1, 6):
        u = use(P.assign(s0=np.maximum(P.s0, share.reindex(P.index).values)), c[h]); k_ = keep_[str(h)]; d = np.where(ag.notna(), np.where(F, *(np.interp(ag.fillna(27), keep_['ages'], k_[p_]) for p_ in 'FD')) * evh.values, 0); w = path[f'off{h}'] + path[f'def{h}']; w = (w - (w * evh).groupby(F).transform('sum') / evh.groupby(F).transform('sum')).fillna(0).values * evh.values          # what the recent path adds (trajectory.py)
        v = k_['even'] * even + k_['special'] * special + d + w; yr[h] = u.assign(gp=u.share * 84, value=v, shown=u.stay * v + (1 - u.stay) * np.minimum(v, low))          # shown: out of the league counts as a freely available player
    # Cap: every team spends to the cap, everyone gets the minimum, the rest is shared by value above a freely available player
    gl = pd.read_csv(root / 'output/value_goalies.csv', index_col='playerId'); gb = pd.read_parquet(root / f'data/raw/box/goalie_box_{T + 1}.parquet'); gb = gb[gb.starter.fillna(False).astype(bool)].sort_values('game_date'); l20 = gb.groupby('team_abbrev').tail(20); gs = (l20.groupby('player_id').size() / 20).reindex(gl.index).fillna(0); ss = (gb.groupby('player_id').size() / gb.groupby('player_id').team_abbrev.last().map(gb.groupby('team_abbrev').size())).reindex(gl.index).fillna(0); gl['share'] = (.6 * gs + .4 * ss).clip(0, .8); gl['tm'] = gb.groupby('player_id').team_abbrev.last().reindex(gl.index); fr = gl.sort_values('minutes', ascending=False).iloc[64:]; rg = np.average(fr.saved50, weights=fr.minutes) / 50; print('spare goalie, goals saved per game', round(rg, 3))
    ga = A.ages(gl.index, T).fillna(28).values; import goalie_growth as GG; gg = json.load(open(root / 'output/goalie_growth.json')); gk = gg['keep']; gshare = {h: GG.share(gg['share'], gl.share, ga, gl.saved50, h) for h in range(1, 6)}; over = {}; share82 = {}
    for h in range(1, 6):
        q = yr[h]; sk = np.maximum(q.value - np.where(F, rp[False], rp[True]), 0) * q.share; go = np.maximum(gl.saved50 / 50 * gk ** h - rg, 0) * 82 * gshare[h]; over[h] = (sk, go)
    v = np.r_[over[1][0].values, over[1][1].values]; money = 32 * (1 - 23 * MINPAY / CAP[T + 1]); top = .20 - MINPAY / CAP[T + 1]; pool = money / v.sum()
    for _ in range(50):                                     # what the 20% maximum keeps from the best goes to everyone else
        full = pool * v >= top; pool = (money - top * full.sum()) / v[~full].sum()
    print('cap share per expected goal above that player:', round(100 * pool, 3), '%', '= $', round(pool * CAP[T + 1], 2), 'M')
    pct = lambda v, h: np.minimum(MINPAY / CAP[T + h] + pool * v, .20)
    names = R[['name', 'team', 'position']]; rec = []
    for i, p in enumerate(P.index):
        n = now.loc[p]; q = st[p]; e = {'id': int(p), 'inj': None if not isinstance(q, tuple) else [q[0], q[1], q[2]], 'now': {x: round(float(n[x]), 1) for x in ['gp'] + STATS}, 'ros': {x: round(float(ros.at[p, x]), 1) for x in ['gp'] + STATS}, 'yr': [{'s': T + h, 'gp': round(float(yr[h].gp[p]), 1), **{x: round(float(yr[h].at[p, x] * yr[h].gp[p]), 1) for x in STATS}, 'v': round(float(yr[h].shown[p]), 1), 'c': round(float(yr[h].value[p]), 1), 'in': round(float(yr[h].stay[p]), 2), 'pct': round(100 * float(pct(over[h][0][p], h)), 2), 'usd': round(float(pct(over[h][0][p], h)) * CAP[T + h], 2)} for h in range(1, 6)]}; rec.append(e)
    gt = games[~games.done]; pw = pd.concat([gt[['home', 'p']].rename(columns={'home': 't'}), gt.assign(p=1 - gt.p)[['away', 'p']].rename(columns={'away': 't'})]).groupby('t').p.agg(['mean', 'size']); sa = gb.groupby('team_abbrev').shots_against.mean(); lg = gb.shots_against.mean(); av = gb.saves.sum() / gb.shots_against.sum(); gr = []
    for p, r in gl.iterrows():
        z = gb[gb.player_id == p]; q = inj.get(key(r['name'])); tm = r.tm if isinstance(r.tm, str) else None; left_ = left.get(tm, np.array([])); n_ = len(left_)
        if q and q[0] != 'Day-To-Day':
            n_ = int((left_ > np.datetime64(q[2]) + np.timedelta64(L.LATE, 'D')).sum()) if q[2] else max(n_ - 14, 0)
        g_ = r.share * n_; sh = (sa.get(tm, lg) * .5 + lg * .5); gaa = sh * (1 - av) - r.saved50 / 50; w = g_ * pw['mean'].get(tm, .5); so = g_ * np.exp(-gaa) * 1.0
        gr.append({'id': int(p), 'inj': None if not q else list(q), 'now': {'gs': len(z), 'w': int((z.decision == 'W').sum()), 'sv': int(z.saves.sum()), 'ga': int(z.goals_against.sum()), 'so': int((z.goals_against == 0).sum())}, 'ros': {'gs': round(g_, 1), 'w': round(w, 1), 'sv': round(g_ * (sh - gaa), 0), 'ga': round(g_ * gaa, 1), 'so': round(so, 1)}, 'yr': [{'s': T + h, 'pct': round(100 * float(pct(over[h][1][p], h)), 2), 'usd': round(float(pct(over[h][1][p], h)) * CAP[T + h], 2), 'gs': round(float(84 * gshare[h][gl.index.get_loc(p)]), 0), 'v': round(float(r.saved50 * gk ** h), 1)} for h in range(1, 6)]})
    json.dump({'skaters': rec, 'goalies': gr, 'cap': CAP}, open(root / 'output/projections.json', 'w')); z = pd.DataFrame([{'n': names.name[e['id']], 't': names.team[e['id']], 'pos': names.position[e['id']], 'pts': e['now']['g'] + e['now']['a'], 'end': e['now']['g'] + e['now']['a'] + e['ros']['g'] + e['ros']['a'], 'gp': e['now']['gp'] + e['ros']['gp'], **{str(q['s']): round(q['g'] + q['a']) for q in e['yr']}, 'pct1': e['yr'][0]['pct'], 'aav': round(np.mean([q['usd'] for q in e['yr']]), 1), 'v5': e['yr'][4]['v']} for e in rec])
    print(z.nlargest(14, 'end').to_string()); print(z.nlargest(14, 'aav').to_string()); print('at the maximum', (z.pct1 >= 19.99).sum(), 'at the minimum', (z.pct1 <= .76).sum(), 'median % ', z.pct1.median()); print(pd.DataFrame([{'n': gl.name[e['id']], **e['ros'], 'pct': e['yr'][0]['pct']} for e in gr]).nlargest(6, 'pct').to_string()); print('hurt matched', sum(1 for e in rec + gr if e['inj']), 'of', len(inj), '| goals per team game', round((sum(e['yr'][0]['g'] for e in rec)) / 32 / 84, 2), 'goalie starts left', round(sum(e['ros']['gs'] for e in gr)), 'of', 2 * len(fut), 'wins', round(sum(e['ros']['w'] for e in gr)), 'of', len(fut))


if __name__ == '__main__':
    t0 = time.time(); {'history': history, 'test': test, 'live': live}.get(mode, lambda: None)(); print('seconds', round(time.time() - t0))
