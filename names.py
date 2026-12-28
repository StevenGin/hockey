"""MoneyPuck's files drop accented letters ("Tim Sttzle"). Take the spelling from SportsDataverse play-by-play, matched by
player id, but only where accented letters are the sole difference."""
import unicodedata
import pandas as pd


def repair(root, names, seasons=(2024, 2025, 2026)):
    """names: Series of names indexed by playerId. Returns it with accents restored."""
    pairs = [(f'event_player_{i}_id', f'event_player_{i}_name') for i in (1, 2, 3)] + [('event_goalie_id', 'event_goalie_name')]
    P = pd.concat([pd.read_parquet(root / f'data/raw/pbp/play_by_play_lite_{y + 1}.parquet', columns=[c for p in pairs for c in p]) for y in seasons])
    L = pd.concat([P[list(p)].set_axis(['id', 'name'], axis=1) for p in pairs]).dropna()
    L['name'] = L.name.astype(str).str.replace('.', ' ', regex=False).str.replace(r'\s+', ' ', regex=True).str.strip()
    good = L.groupby(L.id.astype(float).astype(int)).name.agg(lambda x: x.value_counts().index[0]).reindex(names.index)
    dropped = lambda s: ''.join(c for c in s if c.isascii())
    plain = lambda s: dropped(unicodedata.normalize('NFD', s))
    return pd.Series([g if isinstance(g, str) and not g.isascii() and n in (dropped(g), plain(g)) else n for n, g in zip(names, good)], index=names.index)