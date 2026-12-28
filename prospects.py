"""Prospects: skaters 24 or younger with fewer than 82 NHL games. Usage: prospects.py <project> test | live
Scoring in every league is put on an NHL scale from players who moved between leagues. The outlook is for the next three seasons.
Only players who had already played an NHL game at the time are used, in the test as in the live list, so nothing is learned from
knowing who made it later. Settings fitted on outlooks made to 2015-16, checked on those made 2016-17 to 2022-23."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
root = Path(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else ''
OUT = root / 'data/clean'; NOW = 2026; LEN = {2012: 48, 2019: 70, 2020: 56, 2026: 84}
F = ['one', 'tr', 'nhl', 'age', 'pick', 'D', 'gp', 'toi', 'tr_age']


def read():
    """Player facts and every league season, from the career files."""
    B, R = [], []
    for f in (root / 'data/raw/players').glob('*.json'):
        p = json.loads(f.read_text(encoding='utf-8')); g = lambda k: (p.get(k) or {}).get('default'); d = p.get('draftDetails') or {}
        B.append(dict(playerId=p['playerId'], name=f"{g('firstName')} {g('lastName')}", pos=p.get('position'), birth=p.get('birthDate'), h=p.get('heightInCentimeters'), w=p.get('weightInKilograms'), country=p.get('birthCountry'), pick=d.get('overallPick'), dy=d.get('year'), dt=d.get('teamAbbrev')))
        R += [dict(playerId=p['playerId'], season=s['season'] // 10000, lg=s.get('leagueAbbrev'), kind=s.get('gameTypeId'), gp=s.get('gamesPlayed') or 0, g=s.get('goals') or 0, a=s.get('assists') or 0, club=(s.get('teamName') or {}).get('default')) for s in p.get('seasonTotals') or []]
    b = pd.DataFrame(B).drop_duplicates('playerId').set_index('playerId'); b['birth'] = pd.to_datetime(b.birth); r = pd.DataFrame(R); r = r[(r.kind == 2) & (r.gp > 0)]; return b, r


def nhl():
    o = []
    for T in range(2009, NOW + 1):
        s = pd.read_parquet(root / f'data/raw/box/skater_box_{T + 1}.parquet'); s = s[s.game_id // 10000 % 100 == 2]; m = s.toi.str.split(':', expand=True).astype(float); o.append(s.assign(toi=m[0] + m[1] / 60, gp=1, season=T).groupby(['player_id', 'season'])[['gp', 'goals', 'assists', 'toi']].sum().reset_index())
    return pd.concat(o).rename(columns={'player_id': 'playerId', 'goals': 'g', 'assists': 'a'})


def factors(r, n, upto):
    """What a point per game in each league has been worth in the NHL, from players in both in the same or the following season (24 or younger)."""
    x = r[(r.lg != 'NHL') & (r.season <= upto)]; v = n[n.season <= upto].assign(ppg=lambda q: (q.g + q.a) / q.gp); o = []
    for lag in (0, 1):
        m = x.assign(key=x.season + lag).merge(v[['playerId', 'season', 'gp', 'ppg']], left_on=['playerId', 'key'], right_on=['playerId', 'season'], suffixes=('', '_n')); o.append(m[(m.gp >= 10) & (m.gp_n >= 5) & (m.age <= 24)])
    m = pd.concat(o); w = 1 / (1 / m.gp + 1 / m.gp_n); q = pd.DataFrame({'lg': m.lg, 'a': w * m.ppg, 'b': w * (m.g + m.a) / m.gp, 'n': 1}).groupby('lg').sum(); av = q.a.sum() / q.b.sum(); q['f'] = (q.a + 40 * av * .4) / (q.b + 40 * .4); return q[q.n >= 5].f, q.n


def state(b, r, n, T, fac):
    c = n[n.season <= T].groupby('playerId')[['gp', 'g', 'a', 'toi']].sum(); P = b.join(c, how='inner'); P['age'] = (pd.Timestamp(T + 1, 1, 1) - P.birth).dt.days / 365.25; P = P[(P.age < 25) & (P.gp < 82) & (P.pos != 'G')].copy()
    x = r[(r.lg != 'NHL') & (r.season <= T) & (r.season > T - 3) & r.playerId.isin(P.index)].copy(); x['f'] = x.lg.map(fac); x = x.dropna(subset=['f']); x['w'] = x.gp * .55 ** (T - x.season); q = pd.DataFrame({'playerId': x.playerId, 's': x.w * x.f * (x.g + x.a) / x.gp, 'w': x.w}).groupby('playerId').sum().reindex(P.index).fillna(0)
    D = P.pos == 'D'; base = np.where(D, .16, .24); P['tr'] = (q.s + 12 * base) / (q.w + 12); P['nhl_'] = (P.g + P.a + 25 * P.tr) / (P.gp + 25); P['nhl'] = P.nhl_ - P.tr; P['one'] = 1.; P['agey'] = P.age; P['age'] = P.age - 21; P['pick'] = np.log(P.pick.astype(float).fillna(230).clip(1, 230)) / np.log(230); P['D'] = D.astype(float); P['games'] = P.gp; P['gp'] = P.gp / 82; P['toi'] = P.toi / P.games / 20 * np.minimum(P.games / 20, 1) + .55 * (1 - np.minimum(P.games / 20, 1)); P['tr_age'] = P.tr * P.age; return P


def outcome(P, n, T):
    y = n[(n.season > T) & (n.season <= T + 3)].groupby('playerId')[['gp', 'g', 'a']].sum().reindex(P.index).fillna(0); full = sum(LEN.get(t, 82) for t in range(T + 1, T + 4)); return P.assign(y_gp=y.gp / full, y_pts=(y.g + y.a) / full * 82, y_n=y.gp, T=T, y_reg=(y.gp / full >= .6).astype(float))


def ols(X, y, k=.3):
    return np.linalg.solve(X.T @ X + k * np.diag([0.] + [1.] * (X.shape[1] - 1)), X.T @ y)


def logit(X, y, k=1.):
    b = np.zeros(X.shape[1]); L = k * np.diag([0.] + [1.] * (X.shape[1] - 1))
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ b)); b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + L, X.T @ (y - p) - L @ b)
    return b


def main():
    b, r = read(); n = nhl(); r['age'] = (pd.to_datetime((r.season + 1).astype(str) + '-01-01') - r.playerId.map(b.birth)).dt.days / 365.25; have = n.playerId.isin(b.index); print('NHL players with a career file: %.1f%%' % (100 * n[have].playerId.nunique() / n.playerId.nunique()), '| this season', round(100 * n[(n.season == NOW) & have].playerId.nunique() / n[n.season == NOW].playerId.nunique(), 1))
    sig = lambda z: 1 / (1 + np.exp(-z)); auc = lambda p, y: (pd.Series(np.asarray(p)).rank().values[np.asarray(y) == 1].mean() - (y.sum() + 1) / 2) / (y == 0).sum()
    if mode == 'test':
        f0, _ = factors(r, n, 2015); A = pd.concat([outcome(state(b, r, n, T, f0), n, T) for T in range(2011, 2023)]); tr, te = A[A['T'] + 3 <= 2018], A[A['T'] >= 2018]; res = {}      # nothing the fit saw overlaps the checked outlooks
        for k, c in {'draft pick only': ['one', 'pick', 'D'], 'NHL games so far only': ['one', 'gp', 'toi', 'D'], 'other leagues only': ['one', 'tr', 'age', 'tr_age', 'D'], 'everything': F}.items():
            p = np.maximum(te[c].values @ ols(tr[c].values, tr.y_pts.values), 0); q = sig(te[c].values @ logit(tr[c].values, tr.y_reg.values)); res[k] = {'points r': np.corrcoef(p, te.y_pts)[0, 1], 'typical miss': np.mean(abs(p - te.y_pts)), 'regular: ranks right': auc(q, te.y_reg), 'Brier': np.mean((q - te.y_reg) ** 2)}
        print('fitted', len(tr), 'checked', len(te), 'share who became regulars', te.y_reg.mean().round(3)); print(pd.DataFrame(res).T.round(3).to_string()); print(te.assign(q=q).groupby(pd.cut(q, [0, .1, .25, .5, .75, 1])).agg(said=('q', 'mean'), did=('y_reg', 'mean'), n=('q', 'size')).round(2).to_string())
        json.dump({'n': len(te), 'fit': len(tr), 'rows': {k: {a: float(v) for a, v in q.items()} for k, q in res.items()}}, open(root / 'output/prospects_test.json', 'w')); return
    fac, cnt = factors(r, n, NOW - 1); A = pd.concat([outcome(state(b, r, n, T, fac), n, T) for T in range(2011, 2023)]); P = state(b, r, n, NOW, fac); cur = n[n.season == NOW].set_index('playerId'); X = P[F].values; P['pts'] = np.maximum(X @ ols(A[F].values, A.y_pts.values), 0); P['reg'] = sig(X @ logit(A[F].values, A.y_reg.values)); P['star'] = sig(X @ logit(A[F].values, (A.y_pts >= 50).values.astype(float)))
    s = pd.read_parquet(root / f'data/raw/box/rosters_{NOW + 1}.parquet').sort_values('game_date').groupby('player_id').last(); box = pd.read_parquet(root / f'data/raw/box/skater_box_{NOW + 1}.parquet').sort_values('game_date').groupby('player_id').team_abbrev.last(); recent = n[n.season >= NOW - 1].playerId.unique(); P = P[P.index.isin(recent)]; c = ['tr', 'nhl_', 'agey', 'pick', 'D', 'gp', 'toi']; w = np.array([6, 5, .6, 1.2, 3, .8, 2.]); Z = A[c].values * w; o = []
    for i, p in P.sort_values('pts', ascending=False).iterrows():
        d = np.sqrt(((Z - p[c].values.astype(float) * w) ** 2).sum(1)); near = A.assign(d=d).sort_values('d'); near = near[~near.index.duplicated() & (near.index != i)].head(5); t = r[(r.playerId == i) & (r.season < NOW)].copy(); t = t[t.lg.isin(set(fac.index) | {'NHL'})].sort_values(['season', 'gp']); path = [[int(q.season), q.lg, int(q.gp), int(q.g), int(q.a), None if q.lg == 'NHL' else round(82 * float(fac[q.lg]) * (q.g + q.a) / q.gp)] for q in t.tail(9).itertuples()]
        if i in cur.index:
            q = cur.loc[i]; path.append([NOW, 'NHL', int(q.gp), int(q.g), int(q.a), None])
        o.append({'id': int(i), 'n': p['name'], 'pos': p.pos, 't': box.get(i, s.team_abbr.get(i)) or p['dt'], 'age': round(p.agey, 1), 'h': None if pd.isna(p.h) else int(p.h), 'c': p.country, 'pick': None if pd.isna(b.pick[i]) else int(b.pick[i]), 'dy': None if pd.isna(p.dy) else int(p.dy), 'dt': p['dt'], 'gp': int(p.games), 'tr': round(82 * p.tr), 'pts': round(p.pts, 1), 'reg': round(p.reg, 3), 'star': round(p.star, 3), 'path': path, 'like': [[q['name'], int(q['T']), round(q.y_pts), round(100 * q.y_gp)] for _, q in near.iterrows()]})
    lg = [[k, round(float(v), 3), int(cnt[k])] for k, v in fac.sort_values(ascending=False).items() if cnt[k] >= 20]; json.dump({'players': o, 'leagues': lg}, open(root / 'output/prospects.json', 'w', encoding='utf-8'), ensure_ascii=False); print(lg); print(len(o)); print(pd.DataFrame([{k: v for k, v in q.items() if k not in ('path', 'like')} for q in o[:16]]).to_string()); print(o[0]['path'], o[0]['like'])


if __name__ == '__main__':
    t0 = time.time(); main(); print('seconds', round(time.time() - t0))
