"""Download schedules, box scores, injuries and player careers from SportsDataverse
(CC BY 4.0, sportsdataverse.org). Usage: download_extra.py <project>"""
import sys, json, time, urllib.request, concurrent.futures as cf
from pathlib import Path
root = Path(sys.argv[1]) / 'data/raw'; G = 'https://raw.githubusercontent.com/sportsdataverse/'; R = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
jobs = []
for y in range(2010, 2028):
    jobs += [(G + f'fastRhockey-nhl-data/main/nhl/{d}/parquet/{f}_{y}.parquet', root / 'box' / f'{f}_{y}.parquet') for d, f in (('schedules', 'nhl_schedule'), ('skater_box', 'skater_box'), ('goalie_box', 'goalie_box'))]
jobs += [(R + f'espn_nhl_injuries/injuries_{y}.parquet', root / 'box' / f'injuries_{y}.parquet') for y in (2027,)]
jobs += [(G + 'fastRhockey-nhl-data/main/nhl/rosters/parquet/rosters_2027.parquet', root / 'box' / 'rosters_2027.parquet')]


FAILED = []


def get(j):
    u, p = j
    if p.exists() and p.stat().st_size and '2027' not in p.name:        # this season's files are fetched again every time
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    for i in range(3):
        try:
            part = p.with_name(p.name + '.part'); part.write_bytes(urllib.request.urlopen(u, timeout=60).read()); part.replace(p); return 1
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print('missing', u.rsplit('/', 1)[-1]); return 0
            time.sleep(2 + 3 * i)
        except OSError:
            time.sleep(2 + 3 * i)
    print('failed', u); FAILED.append(u); return 0


def tree(repo, path):
    sha = 'main'
    for part in path.split('/'):
        t = json.load(urllib.request.urlopen(f'https://api.github.com/repos/sportsdataverse/{repo}/git/trees/{sha}', timeout=60)); sha = next(x['sha'] for x in t['tree'] if x['path'] == part)
    return json.load(urllib.request.urlopen(f'https://api.github.com/repos/sportsdataverse/{repo}/git/trees/{sha}', timeout=60))


if __name__ == '__main__':
    with cf.ThreadPoolExecutor(8) as ex:
        print('files', sum(ex.map(get, jobs)), 'of', len(jobs))
    t = tree('fastRhockey-nhl-raw', 'nhl/players'); names = [x['path'] for x in t['tree']]; print('players', len(names), 'truncated', t['truncated'], sum(x['size'] for x in t['tree']) // 1_000_000, 'MB')
    if '--players' in sys.argv:
        with cf.ThreadPoolExecutor(12) as ex:
            print('player files', sum(ex.map(get, [(G + 'fastRhockey-nhl-raw/main/nhl/players/' + n, root / 'players' / n) for n in names])))
    sys.exit(1 if FAILED else 0)
