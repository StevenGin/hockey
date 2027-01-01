# Hockey by the numbers

Ratings for every NHL skater and goalie, built from who was on the ice for every shift, and what follows from them: win chances for every game, playoff odds, projections, fantasy points, contract value and prospects.

**Website: https://stevengin.com/hockey/**

## The three numbers

| Number | What it says |
|---|---|
| **Value** | How good the player is: goals added over 82 games, against an average player at the position. Rank by this one. |
| **Wins added** | Value in wins. About 6 goals are worth one win. |
| **Over a free pickup** | The same, against a player any team could add for free, in the same minutes. |
| **Goals added** | Value for the time a player actually played in a season. |
| **Net** | The rate per 60 minutes, whatever the ice time. |

## How it works

1. **Expected goals.** A model gives every shot its chance of going in (`shot_model.py`), corrected for rinks that record shots differently (`rinks.py`).
2. **Who was on the ice.** Shifts and shots are joined into stretches with the same players out (`presence.py`).
3. **Ratings.** One regression explains every stretch at once, so teammates, opponents, score, shift starts, fatigue and home ice are accounted for (`value.py`). Five seasons count. At even strength each one counts half as much as the season after it; special teams fade more slowly. Shooting skill is added on top at 70%, the part that held up in later seasons (`test_finishing.py`).
4. **Games and playoffs.** Player ratings, updated during the season (`season_ratings.py`), the season so far, goalies, rest and home ice give each win chance. The next three days also use the latest injury report (`lineup.py`). The rest of the season is played out 20,000 times (`predict.py`).
5. **Projections and pay.** Scoring rates, aging and games played give points for five seasons ahead. Future Value comes from how past ratings held up one to five years later, by age (`growth.py`, `goalie_growth.py`), adjusted for each skater's last three seasons (`trajectory.py`) and the chance of leaving the league; style and size were tested and left out (`test_peak.py`, `test_size.py`), and so was Corsi (`test_corsi.py`). Pay shares out the league's cap by value above a freely available player (`project.py`).
6. **Prospects.** Scoring in other leagues is put on an NHL scale (`prospects.py`).

## Tested on seasons it had not seen

| Test | Result | Compared with |
|---|---|---|
| Win chances, 8,510 games, 2019-20 to 2025-26 (log loss, lower is better) | 0.6611, with 59.6% of winners picked | 0.6906 and 53.6% always picking the home team |
| Final standings points from midseason, 2021-22 to 2025-26 | misses by 6.6 | 7.3 keeping the current pace |
| Skater points next season | misses by 9.4 | 10.4 repeating last season |
| Skater points five seasons ahead | misses by 11.3 | 16.3 repeating last season |
| Prospects' points over three seasons | correlation 0.65 | 0.41 from draft position |

Limits: contract figures are estimates of worth, not checked against real salaries, because no free salary data was found. Prospects who have not played an NHL game are not in the data. The shot model is about as accurate as MoneyPuck's, not better.

## Update the site

On Windows, open PowerShell in this folder and run:

```
.\update.cmd
```

It downloads new games, rebuilds this season's numbers, checks them and publishes the website. A normal update takes about 4 minutes plus the download. If a step fails or the numbers look wrong, nothing is published and it says why.

- `--no-publish` does everything except publish.
- `--no-download` reuses the files already here.
- `--full` rebuilds and retests every season. This happens by itself the first time, and downloads about 1.5 GB.

It needs Python 3.13 and Git, and sets up its Python packages in `.hockey-python` in your user folder. On other systems: `pip install -r requirements.txt`, then `python -X utf8 update.py`. Publishing only works for someone who can push to this repository.

On GitHub, `.github/workflows/daily-update.yml` runs the same update every morning at 14:00 UTC and publishes it. It keeps the downloaded data in a cache, so only its first run rebuilds every season. It can also be started by hand from the Actions tab, with options such as `--no-publish`. After it publishes, run `git pull` before pushing your own changes.

The steps and their order are in `update.py`; each script says at the top what it does. Scripts named `test_`, `tune`, `validate`, `compare` and `_lab` are the experiments behind the choices. Everything is set up for 2026-27 and has to be moved to the next season by hand.
## Data and credit

- [MoneyPuck.com](https://moneypuck.com/data.htm): shots and player totals. Free for non-commercial use with credit.
- [SportsDataverse](https://sportsdataverse.org): shifts, play-by-play, schedules, box scores, injuries and player careers, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed and combined here.

Keep any use of this project non-commercial and keep both credits. Not connected to the NHL, its teams or its players. Not betting advice.