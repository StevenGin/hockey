"""Download the MoneyPuck files listed on https://moneypuck.com/data.htm (non-commercial use, credit MoneyPuck.com).
Finished seasons are fetched once, this season's files every time. A file is only replaced when its download is complete.
Usage: download_moneypuck.py <project>   (uses curl, which comes with Windows, macOS and most Linux systems)"""
import subprocess, sys, time
from pathlib import Path
raw = Path(sys.argv[1]) / 'data/raw'; raw.mkdir(parents=True, exist_ok=True)
P, M = 'https://peter-tanner.com/moneypuck/downloads', 'https://moneypuck.com/moneypuck/playerData'
F = {'bios.csv': f'{M}/playerBios/allPlayersLookup.csv', 'shots_2007-2025.zip': f'{P}/shots_2007-2025.zip', 'shots_2026.zip': f'{P}/shots_2026.zip'}
for k in ('skaters', 'goalies', 'lines', 'teams'):
    F[f'season_{k}_2008_2024.zip'] = f'{P}/historicalOneRowPerSeason/{k}_2008_to_2024.zip'
    F.update({f'season_{k}_{y}.csv': f'{M}/seasonSummary/{y}/regular/{k}.csv' for y in (2025, 2026)})
for k in ('skaters', 'goalies'):
    F.update({f'games_{k}_{y}.zip': f'{P}/seasonPlayersSummary/{k}/{y}.zip' for y in ('2008_to_2024', 2025, 2026)})
failed = 0
for name, url in F.items():
    out, part = raw / name, raw / (name + '.part')
    if out.exists() and '2026' not in name and name != 'bios.csv':
        continue
    ok = subprocess.run(['curl', '-sSL', '--fail', '--retry', '3', '--max-time', '900', '-o', str(part), url]).returncode == 0 and part.stat().st_size > 1000
    if ok and name.endswith('.zip'):
        ok = part.read_bytes()[:2] == b'PK'
    if ok:
        part.replace(out); print('ok   ', name, round(out.stat().st_size / 1e6, 1), 'MB', flush=True)
    else:
        print('FAILED', name, flush=True); failed += 1
    time.sleep(1)
sys.exit(1 if failed else 0)