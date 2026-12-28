"""Who was on the ice against whom. Joins SportsDataverse shifts (CC BY 4.0) to MoneyPuck shots and saves, per season,
the regression cross-products for 5v5 expected goals: every attacker, every defender, score state and home ice.
Usage: stints.py <project> [season ...]   (given seasons only: the others are kept as they are)"""
import sys, zipfile, time
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

# Extra columns: attacking team's lead clipped to -3..3 (7), attacking team at home (1), then zone starts for the attacking
# team: offensive-zone and defensive-zone faceoff within FRESH seconds (2), and from FRESH to FADED seconds ago (2)
N_EXTRA, FRESH, FADED = 12, 15, 40
SWAP = np.array([0, 2, 1, 4, 3])                       # the same moment seen by the other team


def faceoffs_of(root, Y):
    """Regular-season faceoffs: game, second, and whose offensive zone (1 = home team's, 2 = away team's, 0 = neutral)."""
    fo = pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{Y + 1}.parquet', columns=['event_type', 'game_id', 'game_seconds', 'zone_code', 'event_owner_team_id', 'home_team_id'])
    fo = fo[(fo.event_type == 'FACEOFF') & (fo.game_id % 1000000 // 10000 == 2)].sort_values(['game_id', 'game_seconds'], kind='stable')
    own = fo.event_owner_team_id.astype(float) == fo.home_team_id.astype(float)
    return fo.assign(z=np.where(fo.zone_code == 'N', 0, np.where((fo.zone_code == 'O') == own, 1, 2)))


def shots_table(root, only=()):
    """Shots with xRaw (MoneyPuck's value) and xGoal (corrected). For some seasons MoneyPuck's xG just after offensive-zone
    faceoffs is far above the goals scored. Where a season's error in a window is beyond 3 standard errors, that window's
    xG is scaled to match goals (relative to the season's overall goals / xG)."""
    f = root / 'data/clean/shots.parquet'
    only = set(only) if f.exists() else set()
    import pyarrow.csv as pc
    cols = ['season', 'game_id', 'time', 'team', 'xGoal', 'goal', 'homeSkatersOnIce', 'awaySkatersOnIce', 'shooterPlayerId', 'goalieIdForShot', 'shotOnEmptyNet']
    t = []
    for n in ('shots_2007-2025.zip', 'shots_2026.zip')[1 if only == {2026} else 0:]:
        z = zipfile.ZipFile(root / 'data/raw' / n)
        with z.open(z.namelist()[0]) as h:
            t.append(pc.read_csv(h, convert_options=pc.ConvertOptions(include_columns=cols)).to_pandas())
    d = pd.concat(t); d = d[d.game_id.between(20000, 29999) & (d.season >= 2009)]
    if only:
        d = d[d.season.isin(only)]
    out, table = [], []
    for Y, s in d.groupby('season'):
        fo = faceoffs_of(root, Y)
        fo = pd.DataFrame({'game_id': fo.game_id % 100000, 't0': fo.game_seconds.astype('int64'), 'z': fo.z}).sort_values('t0', kind='stable')
        s = s.assign(time=s.time.astype('int64'), xRaw=s.xGoal).sort_values('time', kind='stable')
        m = pd.merge_asof(s, fo, left_on='time', right_on='t0', by='game_id', allow_exact_matches=False)
        mine = m.z == np.where(m.team == 'HOME', 1, 2)
        ok = mine & (m.shotOnEmptyNet == 0); ago = m.time - m.t0
        base = m.goal[m.shotOnEmptyNet == 0].sum() / m.xRaw[m.shotOnEmptyNet == 0].sum()
        for a, b in ((1, 2), (3, 5), (6, 8), (9, 15)):
            c = ok & ago.between(a, b); g, x = m.goal[c].sum(), m.xRaw[c].sum() * base
            zscore = (g - x) / np.sqrt(x)
            if abs(zscore) > 3:
                m.loc[c, 'xGoal'] = m.xRaw[c] * g / x
            table.append((Y, f'{a}-{b}s', int(c.sum()), int(g), round(x, 1), round(g / x, 2), round(zscore, 1), 'corrected' if abs(zscore) > 3 else ''))
        out.append(m.drop(columns=['t0', 'z']))
    if only:
        old = pd.read_parquet(f); out.insert(0, old[~old.season.isin(only)])
    else:
        pd.DataFrame(table, columns=['season', 'window', 'shots', 'goals', 'xg', 'ratio', 'z', 'action']).to_csv(root / 'output/xg_correction.csv', index=False)
    pd.concat(out).to_parquet(f)

def one_season(args):
    root, Y = Path(args[0]), args[1]
    sh = pd.read_parquet(root / 'data/clean/shots.parquet', filters=[('season', '==', Y)])
    allsh = sh; sh = sh[sh.time.between(1, 3600)]
    ch = pd.read_parquet(root / f'data/raw/shifts/shifts_{Y + 1}.parquet', columns=['game_id', 'event_team', 'game_seconds', 'ids_on', 'ids_off'])
    goalies = set(pd.read_parquet(root / 'data/clean/goalies.parquet').playerId)
    fo = faceoffs_of(root, Y); fo = fo[fo.game_seconds < 3600]
    ice = []                                                 # corrected-minus-raw xG for everyone on the ice
    faceoffs = {g: (d.game_seconds.values.astype(int), d.z.values) for g, d in fo.groupby('game_id')}
    shots = {g: d for g, d in sh.groupby('game_id')}
    A, Dn, E, H, V, nfo, agree, total, games = [], [], [], [], [], 0, 0, 0, 0      # V: corrected xG, raw xG, goals
    split = lambda s: [int(x) for x in s.split(',')] if isinstance(s, str) and s not in ('0', '') else []
    for gid, c in ch.groupby('game_id'):
        s = shots.get(gid % 100000)
        if s is None or gid % 1000000 // 10000 != 2:
            continue
        sides = {}
        for team, t in c.groupby('event_team'):
            ids, m = {}, np.zeros((60, 3602), np.int16)
            for sec, on, off in zip(t.game_seconds, t.ids_on, t.ids_off):
                if sec > 3600:
                    continue
                for p in split(on):
                    m[ids.setdefault(p, len(ids)), sec + 1] += 1      # on at t means playing from second t+1
                for p in split(off):
                    m[ids.setdefault(p, len(ids)), sec + 1] -= 1
            sides[team] = (np.array(list(ids)), np.cumsum(m[:len(ids)], axis=1)[:, 1:3601] > 0)
        if len(sides) != 2:
            continue
        home_sh = set(s.shooterPlayerId[s.team == 'HOME'].dropna().astype(int))
        k = sorted(sides, key=lambda t: -len(home_sh & set(sides[t][0])))
        (hi, hm), (ai, am) = sides[k[0]], sides[k[1]]
        hs, as_ = ~np.isin(hi, list(goalies)), ~np.isin(ai, list(goalies))
        fix = (s.xGoal - s.xRaw).values
        for i in np.flatnonzero(fix):
            sec, home = int(s.time.values[i]) - 1, s.team.values[i] == 'HOME'
            nh, na = int(s.homeSkatersOnIce.values[i]), int(s.awaySkatersOnIce.values[i])
            for pl, sit, col in ((hi[hs & hm[:, sec]], f'{nh}on{na}', 'F' if home else 'A'), (ai[as_ & am[:, sec]], f'{na}on{nh}', 'A' if home else 'F')):
                ice += [(p, sit, col, fix[i]) for p in pl]
        five = (hm[hs].sum(0) == 5) & (am[as_].sum(0) == 5) & (hm[~hs].sum(0) == 1) & (am[~as_].sum(0) == 1)
        if not five.any():
            continue
        games += 1
        lead = np.zeros(3601)
        for t, tm in zip(s.time[s.goal == 1], s.team[s.goal == 1]):
            lead[int(t):] += 1 if tm == 'HOME' else -1            # applies from the second after the goal
        lead = np.clip(lead[:3600], -3, 3).astype(int)
        zone = np.zeros(3600, int); q = faceoffs.get(gid, ((), ()))
        for t, zz in zip(*q):                                  # a new faceoff replaces the previous one
            zone[t:t + FADED] = 0
            if zz:
                zone[t:t + FRESH] = zz; zone[t + FRESH:t + FADED] = zz + 2
        nfo += len(q[0])
        hm, am, hi, ai = hm[hs], am[as_], hi[hs], ai[as_]
        cut = np.flatnonzero(np.r_[True, (np.diff(hm.astype(np.int8), axis=1) != 0).any(0) | (np.diff(am.astype(np.int8), axis=1) != 0).any(0) | (np.diff(lead) != 0) | (np.diff(zone) != 0)])
        end = np.r_[cut[1:], 3600]
        lab = np.repeat(np.arange(len(cut)), end - cut)
        t = s.time.values.astype(int) - 1
        both5 = (s.homeSkatersOnIce == 5) & (s.awaySkatersOnIce == 5)
        agree += (five[t] & both5).sum(); total += both5.sum()
        ok = five[t]
        xh, xa = (np.array([np.bincount(lab[t[ok & (s.team == w)]], s[c][ok & (s.team == w)], len(cut)) for c in ('xGoal', 'xRaw', 'goal')]).T for w in ('HOME', 'AWAY'))
        use = five[cut]
        for i in np.flatnonzero(use):
            hp, ap, sec = hi[hm[:, cut[i]]], ai[am[:, cut[i]]], end[i] - cut[i]
            L = lead[cut[i]]
            A.append(hp); Dn.append(ap); E.append((L + 3, 1, zone[cut[i]])); H.append(sec); V.append(xh[i])
            A.append(ap); Dn.append(hp); E.append((3 - L, 0, SWAP[zone[cut[i]]])); H.append(sec); V.append(xa[i])
    A, Dn, E, H, V = np.array(A), np.array(Dn), np.array(E), np.array(H) / 3600, np.array(V)
    ids = np.unique(A); n = len(ids); r = np.arange(len(A))
    ex = sp.csr_matrix((np.r_[np.ones(len(A)), E[:, 1], E[:, 2] > 0], (np.r_[r, r, r], np.r_[E[:, 0], np.full(len(A), 7), 7 + np.maximum(E[:, 2], 1)])), (len(A), N_EXTRA))
    J = lambda M: sp.csr_matrix((np.ones(M.size), (np.repeat(r, 5), np.searchsorted(ids, M).ravel())), (len(M), n))
    X = sp.hstack([J(A), J(Dn), ex]).tocsr()
    XX = (X.T @ X.multiply(H[:, None]).tocsr()).toarray()
    np.savez(root / f'data/clean/stint_{Y}.npz', ids=ids, XX=XX, Xy=X.T @ V[:, 0], Xy_raw=X.T @ V[:, 1], Xg=X.T @ V[:, 2],
             yy=float((V[:, 0] ** 2 / H).sum()), gg=float((V[:, 2] ** 2 / H).sum()), hrs=H.sum(), xg=V[:, 0].sum())
    d = allsh.assign(fix=allsh.xGoal - allsh.xRaw); d = d[d.fix != 0]; parts = []
    if len(d):
        nh, na = d.homeSkatersOnIce.astype(int).astype(str), d.awaySkatersOnIce.astype(int).astype(str)
        d['situation'] = np.where(d.team == 'HOME', nh + 'on' + na, na + 'on' + nh)
        for who, col in (('shooterPlayerId', 'I_F_xGoals'), ('goalieIdForShot', 'xGoals')):
            for q in (d, d.assign(situation='all')):
                parts.append(q.rename(columns={who: 'playerId'}).groupby(['playerId', 'situation']).fix.sum().reset_index().assign(col=col))
        q = pd.DataFrame(ice, columns=['playerId', 'situation', 'col', 'fix']); q['col'] = 'OnIce_' + q.col + '_xGoals'
        parts.append(q.groupby(['playerId', 'situation', 'col']).fix.sum().reset_index())
        pd.concat(parts).assign(season=Y).astype({'playerId': int}).to_parquet(root / f'data/clean/xgfix_{Y}.parquet')
    mp = pd.read_parquet(root / 'data/clean/skaters.parquet', columns=['playerId', 'season', 'situation', 'icetime'])
    mp = mp[(mp.season == Y) & (mp.situation == '5on5')].set_index('playerId').icetime / 3600
    q = pd.DataFrame({'mine': pd.Series(np.diag(XX)[:n], ids), 'mp': mp}).fillna(0)
    return f"{Y}: games {games} of {len(shots)}, faceoffs a game {nfo / games:.1f}, stints {len(A) // 2}, 5v5 shots matched {agree / total:.4f}, ice time ratio {q.mine.sum() / q.mp.sum():.4f}, player correlation {q.mine.corr(q.mp):.5f}"


if __name__ == '__main__':
    import concurrent.futures as cf
    root = Path(sys.argv[1]); t0 = time.time()
    todo = [int(y) for y in sys.argv[2:]]; shots_table(root, todo); print('shots ready', round(time.time() - t0), 's', flush=True)
    todo = todo or range(2009, 2027)
    with cf.ProcessPoolExecutor(8) as ex:
        for r in ex.map(one_season, [(str(root), y) for y in todo]):
            print(r, round(time.time() - t0), 's', flush=True)
