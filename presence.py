"""Every stretch of every game with a fixed set of skaters on the ice, in any manpower situation, overtime included:
who was on, for how long, how long they had been out on their shift, how much they had played that night, the score,
and each team's expected goals and goals. SportsDataverse shifts (CC BY 4.0) joined to MoneyPuck shots.
Usage: presence.py <project>   (run stints.py and shot_model.py first: they write shots.parquet and shot_xg.parquet)"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

T = 3900                                              # regulation plus five minutes of overtime
SHIFT = np.array([10, 20, 30, 45, 60])                # shift-age bands in seconds: <10, 10-20, 20-30, 30-45, 45-60, 60+


def one_season(args):
    root, Y = Path(args[0]), args[1]
    sh = pd.read_parquet(root / 'data/clean/shots.parquet', filters=[('season', '==', Y)]); sh = sh[sh.time.between(1, T)]
    ch = pd.read_parquet(root / f'data/raw/shifts/shifts_{Y + 1}.parquet', columns=['game_id', 'event_team', 'game_seconds', 'ids_on', 'ids_off'])
    ch = ch[ch.game_id % 1000000 // 10000 == 2]
    goalies = np.array(sorted(set(pd.read_parquet(root / 'data/clean/goalies.parquet', columns=['playerId']).playerId)))
    shots = {g: d for g, d in sh.groupby('game_id')}
    own = pd.read_parquet(root / 'data/clean/shot_xg.parquet', filters=[('season', '==', Y)]); own = own[own.time.between(1, T)]
    own = {g: d for g, d in own.groupby('game_id')}
    # The play before: zone of the last recorded event (1 = home team's offensive zone, 2 = away team's, 0 = neutral)
    ev = pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{Y + 1}.parquet', columns=['event_type', 'game_id', 'game_seconds', 'zone_code', 'event_owner_team_id', 'home_team_id'])
    ev = ev[ev.event_type.isin(['FACEOFF', 'HIT', 'TAKEAWAY', 'GIVEAWAY', 'SHOT', 'MISSED_SHOT']) & ev.zone_code.isin(['O', 'D', 'N'])].sort_values(['game_id', 'game_seconds'], kind='stable')
    mine = ev.event_owner_team_id.astype(float) == ev.home_team_id.astype(float)
    ev['z'] = np.where(ev.zone_code == 'N', 0, np.where((ev.zone_code == 'O') == mine, 1, 2))
    plays = {g: (d.game_seconds.values.astype(int), d.z.values) for g, d in ev.groupby('game_id')}
    split = lambda s: [int(x) for x in s.split(',')] if isinstance(s, str) and s not in ('0', '') else []
    out, en, meta, use = [], [], [], []
    for gid, c in ch.groupby('game_id'):
        s = shots.get(gid % 100000)
        if s is None:
            continue
        sides = {}
        last = int(min(T, max(3600, s.time.max())))
        for team, t in c.groupby('event_team'):
            ids, m = {}, np.zeros((60, T + 2), np.int16)
            for sec, on, off in zip(t.game_seconds, t.ids_on, t.ids_off):
                if sec > T:
                    continue
                for p in split(on):
                    m[ids.setdefault(p, len(ids)), sec + 1] += 1
                for p in split(off):
                    m[ids.setdefault(p, len(ids)), sec + 1] -= 1
            sides[team] = (np.array(list(ids)), np.cumsum(m[:len(ids)], axis=1)[:, 1:T + 1] > 0)
        if len(sides) != 2:
            continue
        home_sh = set(s.shooterPlayerId[s.team == 'HOME'].dropna().astype(int))
        k = sorted(sides, key=lambda t: -len(home_sh & set(sides[t][0])))
        lead = np.zeros(T + 1)
        for t, tm in zip(s.time[s.goal == 1], s.team[s.goal == 1]):
            lead[int(t):] += 1 if tm == 'HOME' else -1
        full = lead[:T].astype(int); lead = np.clip(full, -3, 3)
        S, change = [], np.diff(full) != 0
        for team in k:
            i, m = sides[team]; g = np.isin(i, goalies); net = m[g].sum(0); i, m = i[~g], m[~g]
            started = np.diff(np.c_[np.zeros(len(i), bool), m].astype(np.int8), axis=1) == 1
            sec = np.arange(T); begin = np.maximum.accumulate(np.where(started, sec, -1), axis=1); age = sec - begin
            played = np.cumsum(m, axis=1) / 60
            n = m.sum(0); band = np.digitize(age, SHIFT)
            share = np.array([((band == b) & m).sum(0) for b in range(6)]) / np.maximum(n, 1)
            mins = (played * m).sum(0) / np.maximum(n, 1)
            change |= (np.diff(m.astype(np.int8), axis=1) != 0).any(0) | (np.diff(net) != 0)
            S.append((i, m, net, n, share, mins))
            use += [(p, x, st) for p, x, st in zip(i, m[:, :last].sum(1), started[:, :last].sum(1))]
        cut = np.flatnonzero(np.r_[True, change]); end = np.r_[cut[1:], T]; dur = end - cut
        inn, nn = [q[2][cut] == 1 for q in S], [q[3][cut] for q in S]                # one net empty: kept apart, see situations.py
        pulled = (inn[0] != inn[1]) & np.logical_and.reduce([(x >= 3) & (x <= 6) for x in nn]) & (cut < last)
        good = np.logical_and.reduce([(q[2][cut] == 1) & (q[3][cut] >= 3) & (q[3][cut] <= 5) for q in S]) & (cut < last)
        dur = np.minimum(end, last) - cut
        lab = np.repeat(np.arange(len(cut)), end - cut); t = s.time.values.astype(int) - 1
        row = {}
        for w, q, tm in (('h', S[0], 'HOME'), ('a', S[1], 'AWAY')):
            on = q[1][:, cut]; o = np.argsort(~on, axis=0, kind='stable')[:6]
            row['p' + w] = np.where(np.take_along_axis(on, o, 0), q[0][o], 0).T
            row['n' + w] = q[3][cut]
            row['sh' + w] = (np.add.reduceat(q[4], cut, axis=1) / (end - cut)).T.astype(np.float32)
            row['mn' + w] = (np.add.reduceat(q[5], cut) / (end - cut)).astype(np.float32)
            y = (s.team == tm).values
            for c2, nm in (('xGoal', 'x'), ('goal', 'g')):
                row[nm + w] = np.bincount(lab[t[y]], s[c2].values[y], len(cut)).astype(np.float32)
        so = own[gid % 100000]; t2 = so.time.values.astype(int) - 1
        for w, tm in (('h', 'HOME'), ('a', 'AWAY')):
            y = (so.team == tm).values
            for c2, nm in (('x', 'o'), ('xf', 'f')):
                row[nm + w] = np.bincount(lab[t2[y]], so[c2].values[y], len(cut)).astype(np.float32)
        pt, pz = plays.get(gid, (np.array([-999]), np.array([0]))); j = np.searchsorted(pt, cut, side='right') - 1
        row['prevz'] = np.where(j >= 0, pz[j], 0); row['prevt'] = np.where(j >= 0, cut - pt[j], 999)
        row.update(dur=dur, start=cut, score=full[cut], lead=lead[cut], game=np.full(len(cut), len(meta)))
        row['neth'], row['neta'] = inn
        en.append({a: b[pulled] for a, b in row.items()})
        row['ph'], row['pa'] = row['ph'][:, :5], row['pa'][:, :5]
        out.append({a: b[good] for a, b in row.items() if a[:3] != 'net'}); meta.append((gid, k[0], k[1]))
    R = {a: np.concatenate([o[a] for o in out]) for a in out[0]}
    np.savez_compressed(root / f'data/clean/presence_{Y}.npz', **R)
    np.savez_compressed(root / f'data/clean/pulled_{Y}.npz', **{a: np.concatenate([o[a] for o in en]) for a in en[0]})
    m = pd.DataFrame(meta, columns=['game_id', 'home', 'away'])
    m.to_parquet(root / f'data/clean/presence_games_{Y}.parquet')
    u = pd.DataFrame(use, columns=['playerId', 'sec', 'shifts']); u = u[u.sec > 0]
    u = u.groupby('playerId').agg(sec=('sec', 'sum'), shifts=('shifts', 'sum'), games=('sec', 'size')); u.to_parquet(root / f'data/clean/presence_players_{Y}.parquet')
    mp = pd.read_parquet(root / 'data/clean/skaters.parquet', columns=['playerId', 'season', 'situation', 'icetime'])
    mp = mp[(mp.season == Y) & (mp.situation == 'all')].set_index('playerId').icetime
    q = u.join(mp).dropna(); tot = R['dur'].sum()
    st = pd.Series(R['dur']).groupby([np.maximum(R['nh'], R['na']), np.minimum(R['nh'], R['na'])]).sum() / 3600 / len(m)
    return (f"{Y}: games {len(m)} of {len(shots)}, stretches {len(R['dur'])}, share of all xG inside them {(R['xh'].sum() + R['xa'].sum()) / sh.xGoal.sum():.3f}, "
            f"ice time against MoneyPuck {q.sec.sum() / q.icetime.sum():.4f} r {q.sec.corr(q.icetime):.5f}, shift {u.sec.sum() / u.shifts.sum():.1f}s, minutes a game " + ' '.join(f'{a}v{b} {v * 60:.1f}' for (a, b), v in st.items()))


if __name__ == '__main__':
    import concurrent.futures as cf
    root = Path(sys.argv[1]); t0 = time.time()
    with cf.ProcessPoolExecutor(8) as ex:
        for r in ex.map(one_season, [(str(root), y) for y in ([int(y) for y in sys.argv[2:]] or range(2009, 2027))]):
            print(r, flush=True)
    print('seconds', round(time.time() - t0))
