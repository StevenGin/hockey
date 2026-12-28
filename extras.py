"""Penalties and faceoffs by player and season, from SportsDataverse play-by-play (CC BY 4.0). Usage: extras.py <project>
Penalties: only those that can create a power play. Fights, misconducts and penalties called on both teams at once are left out."""
import sys
from pathlib import Path
import concurrent.futures as cf
import numpy as np, pandas as pd


def one(a):
    root, Y = a
    d = pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{Y + 1}.parquet', columns=['event_type', 'game_id', 'game_seconds', 'zone_code', 'event_owner_team_id',
        'winning_player_id', 'losing_player_id', 'event_player_1_id', 'event_player_1_type', 'event_player_2_id', 'event_player_2_type', 'penalty_minutes', 'description', 'strength_state'])
    d = d[d.game_id % 1000000 // 10000 == 2]
    p = d[(d.event_type == 'PENALTY') & d.penalty_minutes.isin([2, 4, 5]) & ~d.description.fillna('').str.contains('fight|misconduct', case=False)]
    k = p.groupby(['game_id', 'game_seconds', 'event_owner_team_id']).size().unstack(fill_value=0)
    both = p.groupby(['game_id', 'game_seconds']).event_owner_team_id.nunique().rename('sides')
    p = p.join(both, on=['game_id', 'game_seconds']); p = p[p.sides == 1]
    took = p[p.event_player_1_type == 'PenaltyOn'].groupby('event_player_1_id').size()
    drew = p[p.event_player_2_type == 'DrewBy'].groupby('event_player_2_id').size()
    f = d[(d.event_type == 'FACEOFF') & d.winning_player_id.notna() & d.losing_player_id.notna()]
    e = f[f.strength_state.isin(['5v5', '4v4', '3v3'])]
    o = pd.DataFrame({'took': took, 'drew': drew, 'fo_w': e.groupby('winning_player_id').size(), 'fo_l': e.groupby('losing_player_id').size(),
                      'all_w': f.groupby('winning_player_id').size(), 'all_l': f.groupby('losing_player_id').size()}).fillna(0)
    o.index = o.index.astype(int); o.index.name = 'playerId'
    return o.reset_index().assign(season=Y, n_pen=len(p))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    with cf.ProcessPoolExecutor(6) as ex:
        o = pd.concat(ex.map(one, [(root, y) for y in range(2009, 2027)]))
    o.to_parquet(root / 'data/clean/extras.parquet')
    g = o.groupby('season').agg(pen=('n_pen', 'first'), took=('took', 'sum'), drew=('drew', 'sum'), draws=('all_w', 'sum')); print(g.T.to_string())
