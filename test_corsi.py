"""What does Corsi (every shot attempt, blocked ones too) know that the ratings miss?
Corsi here is the player's team's attempts for and against at 5-on-5 with the player on the ice, minus the same with the player on the bench.
1. How well each number repeats and forecasts next season's chances on its own. 2. What Corsi adds on top of the ratings and the path model.
Needs trajectory.py to have run. Usage: test_corsi.py <project>"""
import sys
from pathlib import Path
root = Path(sys.argv[1]); mode = sys.argv.pop(2) if len(sys.argv) > 2 else ''; sys.path.insert(0, str(root))
import concurrent.futures as cf
import numpy as np, pandas as pd
import trajectory as J
PAIRS = {'corsi': 'shotAttempts', 'blocked': 'blockedShotAttempts', 'unblocked': 'unblockedShotAttempts', 'chances': 'flurryAdjustedxGoals'}


def table():
    d = pd.read_parquet(root / 'data/clean/skaters.parquet'); d = d[d.situation == '5on5']; t = d.groupby(['season', 'team'])
    ice = d.icetime / 3600; game = t.icetime.transform('sum') / 5 / 3600; rest = (game * d.games_played / t.games_played.transform('max') - ice).clip(lower=1); o = d[['playerId', 'season', 'team', 'name', 'position', 'icetime']].copy()
    for k, c in PAIRS.items():
        for s, g in (('for', 'OnIce_F_'), ('against', 'OnIce_A_')):
            whole = d.groupby(['season', 'team'])[g + c].transform('sum') / 5 / game; on = d[g + c] / ice; share = (ice / (ice + rest)).clip(upper=.6); bench = (whole - on * share) / (1 - share); o[f'{k}_{s}'] = (on - bench) * ice / (ice + 5) * (1 if s == 'for' else -1)          # pulled toward zero in short minutes; positive is good
    return o.sort_values('icetime').drop_duplicates(['playerId', 'season'], keep='last').set_index(['season', 'playerId'])


def extra(T, D, C, keys):
    q = C.loc[T].reindex(D['ids']); return {k: np.r_[np.nan_to_num(q[k + '_for'].values) * D['kn'], np.nan_to_num(q[k + '_against'].values) * D['kn']] for k in keys}


def job(h):
    C = table(); S = {}
    for T in range(2012, J.NOW - h): S[T] = J.season(T, h); S[T]['ids'] = J.V.cross(J.V.load(root), T + h)['ids']
    ways = {'rating': [], 'rating + corsi': ['corsi'], 'rating + blocked attempts': ['blocked'], 'rating + unblocked attempts': ['unblocked'], 'rating + chances, raw': ['chances']}; alone = ['corsi', 'unblocked', 'chances']; out = []; E = {T: extra(T, D, C, PAIRS) for T, D in S.items()}; fits = {}
    def fit(Q, tr): N = sum(Q[T].T @ S[T]['N'] @ Q[T] for T in tr); return np.linalg.solve(N + 1e-8 * np.trace(N) / len(N) * np.eye(len(N)), sum(Q[T].T @ S[T]['v'] for T in tr))
    two = lambda D, v: np.column_stack([np.r_[v[:D['n']], np.zeros(D['n'])], np.r_[np.zeros(D['n']), v[D['n']:]]]); base = {T: J.simple(D) for T, D in S.items()}
    Q = {w: {T: np.column_stack([base[T]] + [two(D, E[T][k] / (10 if k != 'chances' else 1)) for k in ks]) for T, D in S.items()} for w, ks in ways.items()}; Q |= {f'{k} alone': {T: two(D, E[T][k]) for T, D in S.items()} for k in alone}; Q['rating alone'] = {T: base[T][:, :1] for T in S}
    for Y in range(max(2019, 2016 + h), J.NOW):
        D = S[Y - h]; tr = [T for T in S if T + h < Y]; sc = lambda p: 2 * p @ D['v'] - p @ D['N'] @ p; r = {'h': h, 'Y': Y, **{w: sc(q[Y - h] @ fit(q, tr)) for w, q in Q.items()}}
        for nm, ks in (('path model', []), ('path model + corsi', ['corsi', 'blocked'])):
            U = [{**S[T], 'Z': np.column_stack([S[T]['Z']] + [E[T][k][i * S[T]['n']:(i + 1) * S[T]['n']] for k in ks for i in (0, 1)])} for T in [*tr, Y - h]]; g, t = J.learn(U[:-1]); r[nm] = sc(base[Y - h] @ g + J.adjust(t, U[-1]['Z'], D['kn']).ravel())
        out.append(r)
    return out, {k: fit(Q['rating + ' + ('corsi' if k == 'corsi' else 'blocked attempts')], list(S))[-2:].round(3).tolist() for k in ('corsi', 'blocked')}


if __name__ == '__main__':
    C = table(); C = C[C.icetime > 400 * 60]; r = {}
    for k in PAIRS:
        v = C[k + '_for'] + C[k + '_against']; n = v.copy(); n.index = n.index.set_levels(n.index.levels[0] - 1, level=0); j = pd.concat([v, n], axis=1, join='inner').dropna(); r[k] = round(np.corrcoef(j.iloc[:, 0], j.iloc[:, 1])[0, 1], 2)
    print('how well it repeats next season, relative to the bench', r)
    with cf.ProcessPoolExecutor(2) as ex: R = list(ex.map(job, (1, 3)))
    d = pd.DataFrame(sum((x[0] for x in R), [])); c = list(d.columns[2:]); g = d.groupby('h')[c].sum(); print('explained on seasons from 2019, rating = 100'); print(pd.concat([(100 * g.div(g.rating, axis=0)).round(1).T.add_prefix('years ahead '), pd.DataFrame({k: (d[k] > d.rating).groupby(d.h).sum() for k in c}).T.add_prefix('better in, h='), pd.DataFrame({'path better with corsi': (d['path model + corsi'] > d['path model']).groupby(d.h).sum()}).T.add_prefix('better in, h=')]).to_string(na_rep='')); print('weights per 10 attempts an hour, attack and defense', [x[1] for x in R])
    s = pd.read_csv(root / 'output/value_skaters.csv').set_index('playerId'); q = C.loc[2026] if 2026 in C.index.get_level_values(0) else C.loc[2025]; q = q.assign(net=q.corsi_for + q.corsi_against, bl=q.blocked_for + q.blocked_against, us=(s.off82 + s.def82).reindex(q.index)).dropna(); z = (q.net - q.net.mean()) / q.net.std() - (q.us - q.us.mean()) / q.us.std(); print('match between Corsi and our even-strength rating', round(np.corrcoef(q.net, q.us)[0, 1], 2), 'per position', {p: round(np.corrcoef(w.net, w.us)[0, 1], 2) for p, w in q.groupby(q.position == 'D')}); show = lambda i: [(q.name[p], q.team[p], round(q.net[p], 1), round(q.us[p], 1)) for p in i]; print('Corsi likes more than we do', show(z.nlargest(8).index)); print('we like more than Corsi does', show(z.nsmallest(8).index))
    for n in ('Kyle Connor', 'Josh Morrissey', 'Dylan Samberg', 'Macklin Celebrini'): print(show(q.index[q.name == n]))
