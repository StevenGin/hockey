"""Turn the raw MoneyPuck files into small tidy tables in data/clean. Usage: python -I prepare.py <project folder>"""
import sys, zipfile
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]); raw = root / 'data/raw'; out = root / 'data/clean'
out.mkdir(parents=True, exist_ok=True)
FIX = {'L.A': 'LAK', 'N.J': 'NJD', 'S.J': 'SJS', 'T.B': 'TBL'}


def opened(name):
    p = raw / name
    if p.suffix == '.csv':
        return p
    z = zipfile.ZipFile(p)
    return z.open([n for n in z.namelist() if n.endswith('.csv')][0])


def season(kind, **kw):
    d = pd.concat([pd.read_csv(opened(f'season_{kind}_{x}'), low_memory=False, **kw)
                   for x in ('2008_2024.zip', '2025.csv', '2026.csv')], ignore_index=True)
    d['team'] = d.team.replace(FIX)
    return d


season('skaters').to_parquet(out / 'skaters.parquet')
season('goalies').to_parquet(out / 'goalies.parquet')
season('teams').to_parquet(out / 'teams.parquet')

lines = season('lines', dtype={'lineId': str})
n = lines.position.map({'line': 3, 'pairing': 2})
bad = lines.lineId.str.len() != n * 7
print('line rows with unparseable ids dropped:', bad.sum())
lines = lines[~bad].copy()
for i in range(3):
    lines[f'p{i}'] = pd.to_numeric(lines.lineId.str[7 * i:7 * i + 7], errors='coerce').fillna(0).astype(int)
keep = ['season', 'team', 'position', 'name', 'p0', 'p1', 'p2', 'games_played', 'icetime',
        'scoreVenueAdjustedxGoalsFor', 'scoreVenueAdjustedxGoalsAgainst', 'goalsFor', 'goalsAgainst']
lines[keep].to_parquet(out / 'lines.parquet')

# Ice time per player per team per season (season files list only one team for traded players)
parts = []
for kind in ('skaters', 'goalies'):
    for y in ('2008_to_2024', '2025', '2026'):
        for c in pd.read_csv(opened(f'games_{kind}_{y}.zip'), chunksize=1_000_000,
                             usecols=['playerId', 'gameId', 'season', 'playerTeam', 'situation', 'icetime']):
            c = c[c.situation == 'all']
            parts.append(c.assign(kind=kind))
g = pd.concat(parts)
g['team'] = g.playerTeam.replace(FIX)
g = g[g.gameId.astype(str).str[4:6] == '02']  # regular season only
g.groupby(['kind', 'season', 'team', 'playerId']).agg(icetime=('icetime', 'sum'), gp=('gameId', 'nunique')).reset_index().to_parquet(out / 'usage.parquet')
for f in out.glob('*.parquet'):
    print(f.name, pd.read_parquet(f).shape)
