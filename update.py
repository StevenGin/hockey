"""Refresh everything: download new games, rebuild the ratings and predictions, check them, and publish the website.
Usage: update.py [--no-publish] [--no-download] [--full]     (on Windows, just run update.cmd)

Normally only this season is rebuilt; finished seasons do not change. --full rebuilds and retests every season, and happens
by itself the first time. Nothing is published if a step fails or the new numbers look wrong. Details go to the logs folder."""
import datetime as dt, json, os, shutil, subprocess, sys, time
from pathlib import Path
import concurrent.futures as cf
root = Path(__file__).resolve().parent; SITE = root / 'docs/data'; LOG = root / 'logs'; NOW = 2026
FILES = ['players', 'situations', 'teams', 'games', 'prospects', 'tests']
RESULTS = ['docs/data', *(f'output/value_{k}.csv' for k in ('skaters', 'goalies', 'teams', 'shares', 'situations', 'aging', 'aging_groups', 'test')), 'output/games.csv', 'output/playoffs.csv']


class Stop(Exception):
    pass


def step(cmd):
    """Run one script in its own process and keep what it prints in logs/."""
    t = time.time(); log = LOG / ('-'.join(c.strip('-').replace('.py', '') for c in cmd.split()) + '.txt')
    env = {**os.environ, 'PYTHONUTF8': '1', 'OPENBLAS_NUM_THREADS': '2', 'OMP_NUM_THREADS': '4'}; a = cmd.split()
    with open(log, 'w', encoding='utf-8') as f:
        code = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-W', 'ignore', str(root / a[0]), '.', *a[1:]], cwd=root, env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
    print(f"  {'done  ' if code == 0 else 'FAILED'} {cmd}  ({time.time() - t:.0f}s)", flush=True)
    if code:
        raise Stop(f'{cmd} failed. Its last lines:\n' + '\n'.join(log.read_text(encoding='utf-8', errors='replace').splitlines()[-6:]) + f'\nThe whole output is in {log.relative_to(root)}')


def stage(name, *cmds):
    print(name, flush=True)
    with cf.ThreadPoolExecutor(len(cmds)) as ex:
        jobs = [ex.submit(step, c) for c in cmds]
    for j in jobs:
        j.result()


def read():
    return {k: json.loads((SITE / f'{k}.json').read_text(encoding='utf-8')) for k in FILES} if all((SITE / f'{k}.json').exists() for k in FILES) else None


def check(new, old):
    """Reasons not to publish."""
    bad = []; say = lambda ok, why: None if ok else bad.append(why)
    P, T, G = new['players'], new['teams']['teams'], new['games']['games']; done = [g for g in G if g[5] is not None]
    say(len(T) == 32, f'{len(T)} teams instead of 32'); say(all(0 < g[8] < 1 for g in G), 'a win chance outside 0 to 100%')
    for k, n in (('po', 16), ('r2', 8), ('cf', 4), ('fi', 2), ('cup', 1)):
        say(abs(sum(t[k] for t in T) - n) < .05, f'playoff chances ({k}) add up to {sum(t[k] for t in T):.2f}, not {n}')
    say(all(p['v'] is not None and abs(p['v']) < 60 for p in P['skaters'] + P['goalies']), 'a player without a sensible Value')
    say(sum(p['yr'] is not None for p in P['skaters']) > .95 * len(P['skaters']), 'many skaters without projections')
    if old:
        b = {p['id']: p['v'] for p in old['players']['skaters'] if not p['small']}; q = [(p['v'], b[p['id']]) for p in P['skaters'] if p['id'] in b]; m = [sum(c) / max(len(q), 1) for c in zip(*q)] or [0, 0]
        r = sum((x - m[0]) * (y - m[1]) for x, y in q) / max((sum((x - m[0]) ** 2 for x, _ in q) * sum((y - m[1]) ** 2 for _, y in q)) ** .5, 1e-9)
        say(len(P['skaters']) >= len(old['players']['skaters']) - 3, f"only {len(P['skaters'])} skaters, was {len(old['players']['skaters'])}"); say(r > .9, f'ratings changed too much at once (match with the last ones {r:.2f}, should be above 0.9)')
        say(len(done) >= sum(g[5] is not None for g in old['games']['games']), 'fewer finished games than last time')
    return bad


def git(*a, ok=True):
    exe = shutil.which('git') or r'C:\Program Files\Git\cmd\git.exe'; r = subprocess.run([exe, *a], cwd=root, capture_output=True, text=True, encoding='utf-8', errors='replace')
    if ok and r.returncode:
        raise Stop(f"git {a[0]} failed: {r.stderr.strip()}")
    return r


def publish(through):
    git('fetch', '-q', 'origin')
    if git('rev-parse', '--abbrev-ref', 'HEAD').stdout.strip() != 'main':
        raise Stop('The project is not on its main branch, so nothing was published.')
    if int(git('rev-list', '--count', 'HEAD..origin/main').stdout):
        raise Stop('GitHub has changes this copy does not. Run "git pull" first, then update again.')
    git('add', '--', *RESULTS)
    if git('diff', '--cached', '--quiet', '--', *RESULTS, ok=False).returncode:
        git('commit', '-q', '-m', f'Update numbers through {through}', '--', *RESULTS)
    if not int(git('rev-list', '--count', 'origin/main..HEAD').stdout):
        print('Nothing has changed since the last update, so there was nothing to publish.'); return
    git('push', '-q', 'origin', 'main'); print('Published. https://stevengin.com/hockey/ shows the new numbers in a minute or two.')


def main():
    t = time.time(); args = set(sys.argv[1:]); unknown = args - {'--no-publish', '--no-download', '--full'}
    if unknown:
        raise Stop(f"Unknown option {' '.join(unknown)}.\n{__doc__}")
    if dt.date.today() >= dt.date(NOW + 1, 7, 15):
        raise Stop(f'This version is set up for {NOW}-{NOW - 1999} only. The scripts need moving to the new season first.')
    LOG.mkdir(exist_ok=True); (root / 'output').mkdir(exist_ok=True); clean = root / 'data/clean'; old = read()
    need = [clean / 'shots.parquet', clean / 'shot_xg.parquet', clean / f'presence_{NOW - 1}.npz', clean / '_schedule.parquet', clean / '_pregame.parquet', clean / 'value_history.parquet', clean / '_trajectory.pkl', clean / f'season_ratings_{NOW - 1}.parquet', *(root / 'output' / f for f in ('value_aging.csv', 'value_aging_groups.csv', 'value_test.csv', 'fade.json', 'growth.json', 'goalie_growth.json', 'predict_test.json', 'project_test.json', 'prospects_test.json'))]
    full = '--full' in args or not all(f.exists() for f in need); y = '' if full else f' {NOW}'
    print('Rebuilding every season. This takes much longer than a normal update.' if full else 'Updating this season.', flush=True)
    if '--no-download' not in args:
        stage('Downloading', 'download_moneypuck.py', 'download_shifts.py', 'download_extra.py --players')
    stage('Shots and penalties', 'prepare.py', 'shot_model.py' + y, 'extras.py')
    stage('Who was on the ice', 'stints.py' + y); stage('Every shift', 'presence.py' + y)
    stage('Schedule and travel', 'context.py build' + y); stage('Rink differences', 'signals.py rink'); stage('Rink corrections', 'rinks.py build')
    if full:
        stage('Aging', 'age_value.py'); stage('How ratings last', 'growth.py', 'goalie_growth.py'); stage('Player paths', 'trajectory.py')
    stage('Player ratings', 'rate_all.py', 'season_ratings.py' + y)
    if full:
        stage('Testing the ratings', 'test_value.py test'); stage('Past seasons', 'project.py history')
        stage('Testing predictions', 'predict.py build'); stage('Testing projections', 'predict.py test', 'project.py test', 'prospects.py test')
        stage('Situations and teams', 'situations.py rate', 'teams.py rate', 'trajectory.py live')
    else:
        stage('Situations, teams and games', 'situations.py rate', 'teams.py rate', 'predict.py build' + y, 'project.py history' + y, 'trajectory.py live')
    stage('Predictions', 'predict.py live', 'prospects.py live'); stage('Projections and pay', 'project.py live'); stage('Website', 'make_site.py')
    new = read(); bad = check(new, old); through = new['games']['through']; done = sum(g[5] is not None for g in new['games']['games'])
    if bad:
        raise Stop('The new numbers look wrong, so they were not published:\n- ' + '\n- '.join(bad))
    print(f"Numbers are through {through}: {done} games, {len(new['players']['skaters'])} skaters, {len(new['players']['goalies'])} goalies. All checks passed in {(time.time() - t) / 60:.1f} minutes.")
    if '--no-publish' in args:
        print('Not published, as asked.')
    else:
        publish(through)


if __name__ == '__main__':
    try:
        main()
    except Stop as e:
        print(f'\nStopped. The website was not changed.\n{e}'); sys.exit(1)