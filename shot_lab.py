"""More ambitious shot models. Usage: shot_lab.py <project> build | run <name> ... | score
build: the five plays before each shot (SportsDataverse play-by-play, CC BY 4.0), only plays logged in an earlier second than the shot.
run:   one model per name, scored on the quarter of games it never saw. Blends are chosen on 2009-18 and confirmed on 2019-26."""
import sys, time
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
from test_shots import ALL, SLOW, CAT
K = 5; TYPES = ['FACEOFF', 'HIT', 'TAKEAWAY', 'GIVEAWAY', 'SHOT', 'MISSED_SHOT', 'BLOCKED_SHOT']
OUT = root / 'data/clean'


def seq(Y):
    e = pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{Y + 1}.parquet', columns=['event_type', 'game_id', 'game_seconds', 'x_fixed', 'y_fixed', 'event_owner_team_id', 'home_team_id', 'event_idx'])
    e = e[e.event_type.isin(TYPES) & e.game_seconds.notna()].sort_values(['game_id', 'game_seconds', 'event_idx'], kind='stable')
    s = pd.read_parquet(OUT / '_shots_test.parquet', columns=['season', 'game_id', 'id', 'time', 'team', 'arenaAdjustedXCordABS', 'yCordAdjusted'], filters=[('season', '==', Y)]).reset_index(drop=True)
    gid = (e.game_id.values % 100000).astype(np.int64); et = gid * 10000 + e.game_seconds.values.astype(np.int64); own = (e.event_owner_team_id.astype(float) == e.home_team_id.astype(float)).values
    x, y = e.x_fixed.astype(float).values, e.y_fixed.astype(float).values; ty = pd.Categorical(e.event_type, TYPES).codes
    home = (s.team == 'HOME').values; st = s.game_id.values.astype(np.int64) * 10000 + s.time.values.astype(np.int64); j = np.searchsorted(et, st, side='left')
    sign = 1 if np.nanmedian(x[own & np.isin(ty, [4, 5])]) > 0 else -1; f = np.where(home, sign, -sign); o = {}; sx, sy = s.arenaAdjustedXCordABS.values, s.yCordAdjusted.values
    alive = np.ones(len(s), bool); last = {k: np.full(len(s), 999.) for k in ('zone', 'att_sh', 'def_ev', 'turn', 'face')}; n_z = np.zeros(len(s))
    for k in range(1, 41):
        i = j - k; ok = alive & (i >= 0); i = np.maximum(i, 0); ok &= gid[i] == s.game_id.values; alive = ok
        dt = np.where(ok, st - et[i], np.nan); same = np.where(ok, own[i] == home, np.nan); ax, ay, t = np.where(ok, x[i] * f, np.nan), np.where(ok, y[i] * f, np.nan), np.where(ok, ty[i], -1)
        if k <= K:
            o.update({f'dt{k}': dt, f'ax{k}': ax, f'ay{k}': ay, f'same{k}': same, f'type{k}': t.astype(float), f'd{k}': np.hypot(ax - sx, ay - sy)})
            if k > 1:
                o[f'gap{k}'] = dt - o[f'dt{k - 1}']; o[f'move{k}'] = np.hypot(ax - o[f'ax{k - 1}'], ay - o[f'ay{k - 1}'])
        for nm, c in (('zone', ax < 25), ('att_sh', (same == 1) & (t >= 4)), ('def_ev', same == 0), ('turn', ((same == 1) & (t == 2)) | ((same == 0) & (t == 3))), ('face', t == 0)):
            q = ok & c & (last[nm] == 999); last[nm][q] = dt[q]
        n_z += ok & (ax > 25) & (last['zone'] == 999)
    o.update({'since_' + k: v for k, v in last.items()}); o['plays_in_zone'] = n_z
    return pd.concat([s[['season', 'game_id', 'id']], pd.DataFrame(o).astype(np.float32)], axis=1), sign, np.nanmean(o['ax1'][(o['type1'] == 4) & (o['same1'] == 1)] > 0)


SEQ = [f'{a}{k}' for k in range(1, K + 1) for a in ('dt', 'ax', 'ay', 'same', 'type', 'd')] + [f'{a}{k}' for k in range(2, K + 1) for a in ('gap', 'move')] + ['since_zone', 'since_att_sh', 'since_def_ev', 'since_turn', 'since_face', 'plays_in_zone']
CATS = CAT + [f'type{k}' for k in range(1, K + 1)]


def data(cols):
    return pd.read_parquet(OUT / '_lab.parquet', columns=list(dict.fromkeys(cols + ['season', 'game_id', 'goal', 'shotOnEmptyNet', 'shotWasOnGoal', 'att', 'dfn'])))


def dense(d, cols, tr):
    """Inputs for a neural net: scaled numbers, clocks on a log scale, categories as switches."""
    cont = [c for c in cols if c not in CATS]; A = d[cont].to_numpy(np.float32, copy=True); L = np.array([c.startswith(('dt', 'gap', 'since', 'time', 'prev_shot_t', 'back2')) or 'Speed' in c or 'speed' in c or c in ('lateral',) for c in cont])
    A[:, L] = np.log1p(np.clip(np.nan_to_num(A[:, L], nan=999), 0, 999)); A = np.nan_to_num(A); m, s = A[tr].mean(0), A[tr].std(0) + 1e-6; A = np.clip((A - m) / s, -5, 5)
    x, y = d.arenaAdjustedXCordABS.to_numpy(), d.arenaAdjustedYCordAbs.to_numpy(); G = [np.exp(-((x - a) ** 2 + (y - b) ** 2) / (2 * 8 ** 2)) for a in range(30, 100, 10) for b in range(0, 45, 10)]          # soft map of the zone
    C = [(d[c].to_numpy() == v) for c in cols if c in CATS for v in np.unique(d[c].dropna())]; return np.column_stack([A] + G + C).astype(np.float32)


def run(name):
    from sklearn.ensemble import HistGradientBoostingClassifier as H, ExtraTreesClassifier as ET
    from sklearn.neural_network import MLPClassifier
    t0 = time.time(); kind, *opt = name.split('|'); cols = ALL + (SEQ if 'seq' in opt else []); d = data(cols); past = next((int(o[1:]) for o in opt if o[0] == 'y'), 2026); before = '2026' in opt or past < 2026; recent = 'recent' in opt
    ok = (d.shotOnEmptyNet == 0).values; te = (d.season == past).values if before else ((d.game_id * 7 + d.season * 13) % 4 == 0).values; tr = ok & ~te & (d.season <= past).values; y = d.goal.values; i = np.flatnonzero(te & ok); seed = next((int(o[1:]) for o in opt if o[0] == 's' and o[1:].isdigit()), 0)
    cat = [cols.index(c) for c in cols if c in CATS]; w = np.where(d.season >= past - 5, 1., .4)[tr] if recent else None
    if kind == 'boost':
        p = H(categorical_features=cat, random_state=seed, **SLOW).fit(d.loc[tr, cols], y[tr], sample_weight=w).predict_proba(d.loc[i, cols])[:, 1]
    if kind == 'boost2':                                    # smaller trees, many more of them
        p = H(categorical_features=cat, random_state=seed, learning_rate=.03, max_iter=1100, max_leaf_nodes=16, min_samples_leaf=400, l2_regularization=50, max_features=.25).fit(d.loc[tr, cols], y[tr]).predict_proba(d.loc[i, cols])[:, 1]
    if kind == 'stages':                                    # reaches the net, then beats the goalie
        g = d.shotWasOnGoal.values.astype(int); a = H(categorical_features=cat, random_state=seed, **SLOW).fit(d.loc[tr, cols], g[tr]).predict_proba(d.loc[i, cols])[:, 1]; k = tr & (g == 1)
        p = a * H(categorical_features=cat, random_state=seed, **SLOW).fit(d.loc[k, cols], y[k]).predict_proba(d.loc[i, cols])[:, 1]
    if kind == 'forest':
        X = d[cols].fillna(-99).to_numpy(np.float32); p = ET(300, min_samples_leaf=25, max_features=.35, max_samples=.35, bootstrap=True, n_jobs=5, random_state=seed).fit(X[tr], y[tr]).predict_proba(X[i])[:, 1]
    if kind == 'net':
        X = dense(d, cols, tr); m = MLPClassifier((192, 96, 48), alpha=3e-4, batch_size=4096, learning_rate_init=2e-3, max_iter=1, warm_start=True, random_state=seed); hold = tr & (((d.game_id * 7 + d.season * 13) % 40) == 1).values; fit = tr & ~hold; best, keep, bad = 9, None, 0
        for ep in range(24):
            if ep in (8, 14):
                m._optimizer.learning_rate_init /= 4; m._optimizer.learning_rate = m._optimizer.learning_rate_init
            m.partial_fit(X[fit], y[fit], classes=[0, 1]) if ep == 0 else m.partial_fit(X[fit], y[fit]); q = np.clip(m.predict_proba(X[hold])[:, 1], 1e-6, 1); l = -np.mean(np.where(y[hold] == 1, np.log(q), np.log(1 - q + 1e-9)))
            if l < best - 1e-6:
                best, bad, p = l, 0, m.predict_proba(X[i])[:, 1]
            else:
                bad += 1
            if bad >= 5 or time.time() - t0 > 480:
                break
    pd.Series(p, d.index[i], name=name).to_frame().to_parquet(OUT / ('_lab_' + name.replace('|', '-') + '.parquet')); return f'{name} {time.time() - t0:.0f} s'


def show():
    from sklearn.metrics import roc_auc_score as auc
    d = pd.read_parquet(OUT / '_lab.parquet', columns=['season', 'game_id', 'goal', 'xGoal', 'att', 'dfn', 'def_pen', 'defendingTeamMaxTimeOnIce', 'shootingTeamAverageTimeOnIce', 'shotOnEmptyNet']); lg = lambda v: np.log(v / (1 - v)); ex = lambda v: 1 / (1 + np.exp(-v))
    P = {f.stem[5:].replace('-', '|'): pd.read_parquet(f).iloc[:, 0].clip(1e-5, 1 - 1e-5) for f in sorted(OUT.glob('_lab_*.parquet')) if '-y20' not in f.stem}
    ll = lambda y, p: np.where(y == 1, np.log(p), np.log(1 - p)); leak = ((d.def_pen == 0) & (d.att > d.dfn)) | ~(d.defendingTeamMaxTimeOnIce > 0) | ~(d.shootingTeamAverageTimeOnIce > 0)
    for lab, names in (('held-out games', [k for k in P if '2026' not in k]), ('2026, trained on earlier seasons only', [k for k in P if '2026' in k])):
        if not names:
            continue
        Q = pd.DataFrame({k: P[k] for k in names}).dropna().join(d); parts = [('09-18', 2009, 2018), ('19-22', 2019, 2022), ('23-25', 2023, 2025), ('2026', 2026, 2026)] if 'held' in lab else [('2026', 2026, 2026)]
        Z = {k: Q[k] for k in names}; Z['MoneyPuck'] = Q.xGoal.clip(1e-5, 1 - 1e-5)
        if 'held' in lab and len(names) > 2:                                                      # blend weights from 2009-18 only
            from scipy.optimize import minimize
            t = (Q.season <= 2018).values; L = np.column_stack([lg(Q[k]) for k in names]); y = Q.goal.values; f = lambda w: -ll(y[t], np.clip(ex(L[t] @ np.abs(w)), 1e-6, 1 - 1e-6)).mean()
            w = np.abs(minimize(f, np.full(len(names), 1 / len(names)), method='L-BFGS-B').x); Z['BLEND'] = pd.Series(ex(L @ w), Q.index); print('blend', {k: round(float(v), 2) for k, v in zip(names, w) if v > .01}); np.save(OUT / '_lab_w.npy', w)
        elif len(names) > 1:
            Z['AVERAGE'] = ex(sum(lg(Q[k]) for k in names) / len(names))
        R = []
        for k, z in Z.items():
            r = {'model': k}
            for n, a, b in parts:
                m = (Q.season.between(a, b) & ~leak.reindex(Q.index)).values; y = Q.goal.values[m]; base = ll(y, np.full(m.sum(), y.mean())).mean(); r['AUC ' + n] = auc(y, z.values[m]); r['% ' + n] = 100 * (1 - ll(y, z.values[m]).mean() / base)
                e = m & (Q.att == Q.dfn).values; r['even ' + n] = auc(Q.goal.values[e], z.values[e])
            R.append(r)
        print(lab); print(pd.DataFrame(R).set_index('model').round(4).to_string())


if __name__ == '__main__':
    t0 = time.time()
    if sys.argv[2] == 'build':
        with cf.ProcessPoolExecutor(6) as ex:
            r = list(ex.map(seq, range(2009, 2027)))
        print('attack direction and share of previous own shots at that end', [(s, round(float(q), 3)) for _, s, q in r]); S = pd.concat([a for a, _, _ in r])
        d = pd.read_parquet(OUT / '_shots_test.parquet'); g = pd.concat([pd.read_csv(root / 'data/raw' / n, usecols=['season', 'game_id', 'id', 'shotWasOnGoal']) for n in ('shots_2007-2025.zip', 'shots_2026.zip')])
        k = ['season', 'game_id', 'id']; n = len(d); d = d.drop_duplicates(k).merge(S.drop_duplicates(k), on=k, how='left').merge(g[g.game_id.between(20000, 29999)].drop_duplicates(k), on=k, how='left'); print(n, len(d), 'with a play before', d.dt1.notna().mean().round(4))
        for c in d.columns:
            if d[c].dtype == np.float64:
                d[c] = d[c].astype(np.float32)
        d.to_parquet(OUT / '_lab.parquet')
    elif sys.argv[2] == 'run':
        with cf.ProcessPoolExecutor(3) as ex:
            for r in ex.map(run, sys.argv[3:]):
                print(r, flush=True)
    else:
        show()
    print('seconds', round(time.time() - t0))
