"""Every skater and goalie who has played this season, valued in expected goals. Usage: rate_all.py <project>
Value per 82 games = rate in each situation x the minutes the player gets there + penalties. Average at the position = 0."""
import sys
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import numpy as np, pandas as pd
import model as M, value as V, aging as A, names as N
Y = 2026; D = V.load(root); f = V.fit(D, Y, sd=True); s = V.cross(D, Y); n = len(s['ids'])
h = pd.DataFrame(np.diag(s['N'])[:4 * n].reshape(4, n).T, index=s['ids'], columns=['evh', '_', 'pph', 'pkh'])   # hours this season
cur = D['skaters'][(D['skaters'].season == Y) & (D['skaters'].situation == 'all')].set_index('playerId')
R = cur[['name', 'team', 'position', 'F', 'games_played', 'icetime', 'I_F_goals', 'I_F_points']].rename(columns={'games_played': 'gp', 'I_F_goals': 'g', 'I_F_points': 'pts'})
R = R.join(h[['evh', 'pph', 'pkh']]).join(f.drop(columns='F')).join(pd.read_parquet(root / f'data/clean/presence_players_{Y}.parquet')[['shifts']])
R[['evh', 'pph', 'pkh']] = R[['evh', 'pph', 'pkh']].fillna(0)
for k in V.BLOCKS:
    R[k] = R[k].fillna(f[k][f.h_ev_off < 15].mean())
    hk = R[{'ev_off': 'evh', 'ev_def': 'evh', 'pp_off': 'pph', 'pk_def': 'pkh'}[k]]
    R[k] -= (R[k] * hk).groupby(R.F).transform('sum') / hk.groupby(R.F).transform('sum')      # against the average at the position
# Suppression in context, this season at even strength: chances allowed per 60 while on, and the forwards they were allowed by
C = s['N'][n:2 * n, :n]; fw = D['skaters'][D['skaters'].season == Y].groupby('playerId').F.first().reindex(s['ids']).fillna(True).values.astype(float); o = f.ev_off.reindex(s['ids']).fillna(0).values
o = o - np.average(o, weights=np.diag(s['N'])[:n] * fw + 1e-9)          # against the average forward
faced = 3 * (C @ (o * fw)) / np.maximum(C @ fw, 1e-9)                    # a line of three
ctx = pd.DataFrame({'against': s['v']['flurry'][n:2 * n] / np.maximum(np.diag(s['N'])[n:2 * n], 1e-9), 'faced': faced}, index=s['ids']); R = R.join(ctx)
R['minutes'] = R.icetime / 60; R['toi'] = R.minutes / R.gp; R['shift'] = R.icetime / R.shifts
# Penalties: net power-play expected goals per penalty, times the player's rate, pulled toward average
r = V.rows(D, Y); w, x, st = r['w'], r['V']['flurry'], r['st']; ev = x[st <= 2].sum() / w[st <= 2].sum(); pp = (st >= 3) & (st <= 5); sh = st >= 6
e = pd.read_parquet(root / 'data/clean/extras.parquet'); val = (x[pp].sum() - x[sh].sum()) / e[e.season == Y].n_pen.iloc[0]
W = M.window(e, Y); W = M.wsum(W, ['took', 'drew', 'all_w', 'all_l']); H = M.wsum(M.window(D['skaters'][D['skaters'].situation == 'all'], Y), ['icetime', 'games_played'])
R = R.join(W).join(H.rename(columns={'icetime': 'wsec', 'games_played': 'wgp'})); R[['took', 'drew', 'all_w', 'all_l']] = R[['took', 'drew', 'all_w', 'all_l']].fillna(0)
wh = R.wsec / 3600; net = R.drew - R.took; av = net.groupby(R.F).transform('sum') / wh.groupby(R.F).transform('sum')
R['pen60'] = val * (net - av * wh) / (wh + 10)
g82 = 82 / R.gp
R['even'] = (R.ev_off + R.ev_def) * R.evh * g82; R['off82'] = R.ev_off * R.evh * g82; R['def82'] = R.ev_def * R.evh * g82
R['ppv'] = R.pp_off * R.pph * g82; R['pkv'] = R.pk_def * R.pkh * g82; R['penv'] = R.pen60 * R.minutes / 60 * g82
R['value'] = R.even + R.ppv + R.pkv + R.penv; R['per60'] = R.value / (R.toi * 82 / 60); R['sofar'] = R.value * R.gp / 82
sd = f[['sd_ev', 'sd_pp_off', 'sd_pk_def']].reindex(R.index); sd = sd.fillna(sd.max())
R['pm'] = np.sqrt((sd.sd_ev * R.evh) ** 2 + (sd.sd_pp_off * R.pph) ** 2 + (sd.sd_pk_def * R.pkh) ** 2) * g82
R['small'] = wh < 15                                          # under 15 hours over the window
fin = M.rate(D, Y, dict(spread=1.0)).finish.reindex(R.index); R['finishing'] = fin.fillna(0) * R.toi * 82 / 60
# Box score: what goals, assists, ice time and penalty minutes alone would say
sk = M.window(D['skaters'], Y); a = M.wsum(sk[sk.situation == 'all'], ['games_played', 'I_F_goals', 'I_F_primaryAssists', 'I_F_secondaryAssists', 'penalityMinutes', 'icetime']).reindex(R.index)
X = np.c_[np.ones(len(R)), a.I_F_goals / a.games_played, (a.I_F_primaryAssists + a.I_F_secondaryAssists) / a.games_played, a.icetime / a.games_played / 60, a.penalityMinutes / a.games_played]
R['box'] = np.nan
for g in (True, False):
    m = (R.F == g).values; q = m & ~R.small.values; ww = np.sqrt(R.wgp.values[q]); c = np.linalg.lstsq(X[q] * ww[:, None], R.value.values[q] * ww, rcond=None)[0]; R.loc[m, 'box'] = X[m] @ c
R['gap'] = R.value - R.box
R['age'] = (pd.Timestamp('2026-12-27') - A.birth().reindex(R.index)).dt.days / 365.25
t = pd.read_csv(root / 'output/value_aging.csv', index_col='age'); an = A.ages(R.index, Y + 1).clip(19, 39)
d = pd.Series(np.where(R.F, np.interp(an, t.index, t.off_F + t.def_F), np.interp(an, t.index, t.off_D + t.def_D)), R.index).where(an.notna())
for g in (True, False):
    m = (R.F == g) & d.notna(); d[m] -= np.average(d[m], weights=R.evh[m] + 1e-9)
R['change'] = d * R.evh * g82; R['next'] = R.value + R.change
R['name'] = N.repair(root, R.name); assert len(R) == len(cur) and R.value.notna().all()
cols = ['name', 'team', 'position', 'age', 'gp', 'g', 'pts', 'minutes', 'toi', 'shift', 'evh', 'pph', 'pkh', 'value', 'pm', 'per60', 'sofar', 'off82', 'def82', 'ppv', 'pkv', 'penv', 'finishing', 'against', 'faced', 'box', 'gap', 'change', 'next', 'took', 'drew', 'all_w', 'all_l', 'small']
R[cols].sort_values('value', ascending=False).round(3).to_csv(root / 'output/value_skaters.csv', index_label='playerId', encoding='utf-8-sig')
G = M.rate_goalies(D, Y); gc = D['goalies'][(D['goalies'].season == Y) & (D['goalies'].situation == 'all')].set_index('playerId')
G = G.loc[G.index.isin(gc.index[gc.icetime > 0])].copy(); G['gp'] = gc.games_played; G['minutes'] = gc.icetime / 60; G['gsax'] = gc.xGoals - gc.goals; G['saved50'] = G.gsax60 * 50
G['age'] = (pd.Timestamp('2026-12-27') - A.birth().reindex(G.index)).dt.days / 365.25; G['small'] = G.hrs < 15; G['name'] = N.repair(root, G.name)
G[['name', 'team', 'age', 'gp', 'minutes', 'gsax', 'saved50', 'small']].sort_values('saved50', ascending=False).round(3).to_csv(root / 'output/value_goalies.csv', index_label='playerId', encoding='utf-8-sig')
print(len(R), 'skaters', len(G), 'goalies; small samples', R.small.sum(), G.small.sum(), '| no age', R.age.isna().sum(), '| xG per penalty', round(val, 3), '| even-strength xG per 60', round(ev, 2))
pd.set_option('display.width', 250); big = R[~R.small]; c = ['name', 'team', 'position', 'gp', 'toi', 'shift', 'value', 'pm', 'off82', 'def82', 'ppv', 'pkv', 'penv', 'finishing', 'against', 'faced', 'gap', 'change']
for t2, q in (('TOP', big.nlargest(14, 'value')), ('BOTTOM', big.nsmallest(5, 'value')), ('TOP D', big[~big.F].nlargest(8, 'value')), ('SHUTDOWN D', big[~big.F].nlargest(8, 'def82')), ('SHUTDOWN F', big[big.F].nlargest(8, 'def82')), ('GAP F', big[big.F].nlargest(6, 'gap')), ('GAP D', big[~big.F].nlargest(6, 'gap')), ('IMPROVE', big.nlargest(4, 'change')), ('DECLINE', big.nsmallest(4, 'change'))):
    print(t2); print(q[c].round({'against': 2, 'faced': 2, **{x: 1 for x in c[4:] if x not in ('against', 'faced')}}).to_string(index=False))
print('sd of value', R.value.std().round(2), 'median +-', R.pm.median().round(2), 'correlation with old ratings', big.value.corr(pd.read_csv(root / 'output/skaters.csv').set_index('playerId').war82).round(3))
