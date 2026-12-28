"""Download NHL shift tables and play-by-play (for faceoff zones) from SportsDataverse (CC BY 4.0, credit SportsDataverse):
https://github.com/sportsdataverse/fastRhockey-nhl-data   Usage: download_shifts.py <project>"""
import sys, json, urllib.request, concurrent.futures as cf
from pathlib import Path
api = 'https://api.github.com/repos/sportsdataverse/fastRhockey-nhl-data/contents/nhl/'
files = []
for kind, folder in (('shifts/parquet', 'shifts'), ('pbp_lite/parquet', 'pbp')):
    out = Path(sys.argv[1]) / 'data/raw' / folder; out.mkdir(parents=True, exist_ok=True)
    files += [dict(f, out=out) for f in json.load(urllib.request.urlopen(api + kind, timeout=30))]
print(sum(f['size'] for f in files) // 1_000_000, 'MB in', len(files), 'files')


def get(f):
    p = f['out'] / f['name']
    if not p.exists() or p.stat().st_size != f['size']:
        p.write_bytes(urllib.request.urlopen(f['download_url'], timeout=100).read())
    return f['name'], p.stat().st_size


with cf.ThreadPoolExecutor(4) as ex:
    for r in ex.map(get, files):
        print(*r)
