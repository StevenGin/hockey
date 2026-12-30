"""Packs the results into the website's data files (docs/data). Usage: make_site.py <project>"""
import sys, json
from pathlib import Path
root = Path(sys.argv[1]); sys.path.insert(0, str(root)); sys.argv[2:] = ['x']
import numpy as np, pandas as pd
import project as PR
O = root / 'output'; W = root / 'docs/data'; W.mkdir(parents=True, exist_ok=True); NOW = 2026


def clean(x):
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (bool, np.bool_)): return bool(x)
    if isinstance(x, (float, np.floating)): return None if not np.isfinite(x) else (int(x) if float(x).is_integer() else float(x))
    if isinstance(x, np.integer): return int(x)
    return x


def save(name, x):
    p = W / name; p.write_text(json.dumps(clean(x), ensure_ascii=False, separators=(',', ':'), allow_nan=False), encoding='utf-8'); print(name, p.stat().st_size // 1000, 'KB')


def strength(r):
    """Chance of beating an average team on neutral ice, in %, and the points each part adds to 50. Parts share the total in proportion."""
    c = [getattr(r, 's_' + k) for k in ('players', 'xg', 'gd', 'goalie')]; z = sum(c); p = 1 / (1 + np.exp(-z)) - .5; k = p / z if abs(z) > 1e-6 else .25
    return {'str': round(float(50 + 100 * p), 1), **{'s' + a: round(float(100 * k * v), 1) for a, v in zip(('p', 'x', 'g', 'k'), c)}}


def main():
    S = pd.read_csv(O / 'value_skaters.csv'); G = pd.read_csv(O / 'value_goalies.csv'); T = pd.read_csv(O / 'value_teams.csv'); g = pd.read_csv(O / 'games.csv'); P = pd.read_csv(O / 'playoffs.csv'); J = json.load(open(O / 'projections.json')); js = {e['id']: e for e in J['skaters']}; jg = {e['id']: e for e in J['goalies']}
    y = PR.yearly(PR.seasons()); h = pd.read_parquet(root / 'data/clean/value_history.parquet').set_index(['playerId', 'season'])[['value', 'gp']]; y[['v', 'vgp']] = h.reindex(pd.MultiIndex.from_frame(y[['playerId', 'season']])).values; H = {i: [[int(r.season), int(r.gp), int(r.g), int(r.a), None if np.isnan(r.v) else round(r.v, 1), None if np.isnan(r.v) or r.vgp < 10 or r.season == NOW else round(r.v * 82 / r.vgp, 1)] for r in q.itertuples()] for i, q in y[y.playerId.isin(S.playerId)].sort_values('season').groupby('playerId')}
    # this season's own worth comes from the ratings file so every page shows one number
    k = pd.read_parquet(root / 'data/clean/skaters.parquet', columns=['playerId', 'season', 'situation', 'I_F_xGoals']); xg = k[(k.season == NOW) & (k.situation == 'all')].groupby('playerId').I_F_xGoals.sum()      # the player's own shots
    # a free pickup: skaters outside the 12 forwards and 6 defensemen a team that play most, as in project.py. Their rate, over the player's own minutes
    free = {}
    for d, n in ((False, 12 * 32), (True, 6 * 32)):
        q = S[(S.position == 'D') == d].sort_values('minutes', ascending=False).iloc[n:].query('gp >= 5'); free[d] = np.average(q.value / q.toi, weights=q.minutes)
    S['vf'] = S.value - (S.position == 'D').map(free) * S.toi; print('free pickup, goals per 60 against average: forwards', round(free[False] * 60 / 82, 3), 'defense', round(free[True] * 60 / 82, 3))
    r1 = lambda v: round(float(v), 1); out = []
    for r in S.itertuples():
        e = js.get(r.playerId, {}); q = H.get(r.playerId, [])
        if q and q[-1][0] == NOW: q[-1][4] = r1(r.sofar)
        out.append({'id': r.playerId, 'n': r.name, 't': r.team, 'p': r.position, 'age': r1(r.age), 'gp': r.gp, 'g': r.g, 'xg': r1(xg.get(r.playerId, 0)), 'pts': r.pts, 'min': round(r.minutes), 'toi': r1(r.toi), 'v': r1(r.value), 'vf': r1(r.vf), 'w': r1(r.sofar), 'net': round(r.per60, 2), 'off': r1(r.off82), 'def': r1(r.def82), 'pp': r1(r.ppv), 'pk': r1(r.pkv), 'pen': r1(r.penv), 'fin': r1(r.finishing), 'pm': r1(r.pm), 'ag': round(r.against, 2), 'small': r.small, 'hist': q, 'inj': e.get('inj'), 'now': e.get('now'), 'ros': e.get('ros'), 'yr': e.get('yr')})
    gl = []
    for r in G.itertuples():
        e = jg.get(r.playerId, {}); gl.append({'id': r.playerId, 'n': r.name, 't': r.team, 'p': 'G', 'age': r1(r.age), 'gp': r.gp, 'min': round(r.minutes), 'v': r1(r.saved50), 'w': r1(r.gsax), 'small': r.small, 'inj': e.get('inj'), 'now': e.get('now'), 'ros': e.get('ros'), 'yr': e.get('yr')})
    save('players.json', {'skaters': out, 'goalies': gl, 'cap': J['cap']})
    k = pd.read_csv(O / 'value_situations.csv'); order = {s: i for i, s in enumerate(k.sit.unique())}; k['o'] = k.sit.map(order); save('situations.json', {'names': list(order), 'rows': {int(i): [[int(r.o), round(r.minutes), r.gf, r.ga, round(r.xf60, 2), round(r.xa60, 2), round(r.net, 2), r1(r.worth), r.small] for r in q.sort_values('o').itertuples()] for i, q in k.groupby('playerId')}})
    t = T.merge(P, on='team', suffixes=('', '_p')); adds = {a: [[int(r.playerId), round(r.wins, 2)] for r in q.sort_values('wins', ascending=False).itertuples()] for a, q in pd.read_csv(O / 'value_shares.csv').groupby('team')}; save('teams.json', {'home': .144, 'teams': [{'t': r.team, 'n': r.name, 'div': r.division_name, 'rank': r.rank, 'off': r1(r.offense), 'def': r1(r.prevented), 'pp': r1(r.power_play), 'pk': r1(r.penalty_kill), 'pen': r1(r.penalties), 'gl': r1(r.goalies), 'fin': r1(r.finishing), 'tot': r1(r.total), 'adds': adds[r.team], 'gp': r.gp, 'w': r.w, 'l': r.gp - r.w - r.otl, 'otl': r.otl, 'pts': r.pts, 'proj': r1(r.points), 'lo': r.p10, 'hi': r.p90, 'po': round(r.playoffs, 3), 'dv': round(r.division, 3), 'r2': round(r.round2, 3), 'cf': round(r.conf_final, 3), 'fi': round(r.final, 3), 'cup': round(r.cup, 3), 's': round(float(np.log(r.strength / (1 - r.strength))), 3), **strength(r)} for r in t.itertuples()]})
    save('games.json', {'through': g[g.done].date.max(), 'games': [[r.game_id, r.date, r.game_time, r.home, r.away, r.home_score if r.done else None, r.away_score if r.done else None, int(r.ot), round(r.p, 3), r.hs if r.done else round(r.hs, 1), r.as_ if r.done else round(r.as_, 1)] for r in g.itertuples()]})
    save('prospects.json', json.load(open(O / 'prospects.json', encoding='utf-8'))); a = pd.read_csv(O / 'value_aging_groups.csv'); save('tests.json', {'ages': [[('≤22' if q.ages.startswith('22') else q.ages), *(round(float(q[c + e]), 3) for c in ('off_F', 'off_D', 'def_F', 'def_D') for e in ('', '_range')), int(q.n_F), int(q.n_D)] for _, q in a.iterrows()], 'predict': json.load(open(O / 'predict_test.json')), 'project': json.load(open(O / 'project_test.json')), 'prospects': json.load(open(O / 'prospects_test.json')), 'rating': pd.read_csv(O / 'value_test.csv').values.tolist()})


main()
