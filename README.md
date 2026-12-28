# Hockey by the numbers

Ratings for every NHL skater and goalie, built from who was on the ice for every shift, and what follows from them: win chances for every game, playoff odds, projections, fantasy points, contract value and prospects.

**Website: https://stevengin.github.io/hockey/**

## The three numbers

| Number | What it says |
|---|---|
| **Value** | How good the player is: expected goals added over 82 games, against an average player. Rank by this one. |
| **Worth** | What that has added so far this season. |
| **Net** | The rate per 60 minutes, whatever the ice time. |

## How it works

1. **Expected goals.** A model gives every shot its chance of going in (`shot_model.py`), corrected for rinks that record shots differently (`rinks.py`).
2. **Who was on the ice.** Shifts and shots are joined into stretches with the same players out (`presence.py`).
3. **Ratings.** One regression explains every stretch at once, so teammates, opponents, score, shift starts, fatigue and home ice are accounted for (`value.py`). Five seasons count, recent ones more.
4. **Games and playoffs.** Player ratings, the season so far, goalies, rest and home ice give each win chance. The rest of the season is played out 20,000 times (`predict.py`).
5. **Projections and pay.** Scoring rates, aging and games played give points for five seasons ahead. Pay shares out the league's cap by value above a freely available player (`project.py`).
6. **Prospects.** Scoring in other leagues is put on an NHL scale (`prospects.py`).

## Tested on seasons it had not seen

| Test | Result | Compared with |
|---|---|---|
| Picking winners, 8,510 games, 2019-20 to 2025-26 | 59.7% | 53.6% always picking the home team |
| Final standings points from midseason, 2021-22 to 2025-26 | misses by 6.7 | 7.3 keeping the current pace |
| Skater points next season | misses by 9.4 | 10.4 repeating last season |
| Skater points five seasons ahead | misses by 11.3 | 16.3 repeating last season |
| Prospects' points over three seasons | correlation 0.65 | 0.41 from draft position |

Limits: contract figures are estimates of worth, not checked against real salaries, because no free salary data was found. Prospects who have not played an NHL game are not in the data. The shot model is about as accurate as MoneyPuck's, not better.

## Run it yourself

Python 3.11 or later: `pip install numpy pandas scipy scikit-learn pyarrow`. Downloads take about 3 GB and are not included here.

`download.ps1` (Windows PowerShell) gets the files listed on [MoneyPuck's data page](https://moneypuck.com/data.htm); elsewhere, download them into `data/raw` by hand. Then, with `.` as the project folder:

```
python download_shifts.py .
python download_extra.py . --players
python prepare.py .
python stints.py .
python shot_model.py .
python extras.py .
python presence.py .
python context.py . build
python signals.py . rink
python rinks.py . build
python age_value.py .
python rate_all.py .
python situations.py . rate
python teams.py . rate
python test_value.py . test
python project.py . history
python project.py . test
python predict.py . build
python predict.py . test
python predict.py . live
python project.py . live
python prospects.py . test
python prospects.py . live
python make_site.py .
```

`predict.py . live` has to run before `project.py . live`, which uses its schedule. The site is plain files in `docs`; to see it locally, run `python -m http.server --directory docs`. Scripts named `test_`, `tune`, `validate`, `compare` and `_lab` are the experiments behind the choices.

The season is set by `NOW = 2026` (2026-27) in several scripts. Download scripts skip files that already exist, so delete this season's files in `data/raw` first to refresh them. The site does not update itself: numbers change when these steps are run again and pushed.

## Data and credit

- [MoneyPuck.com](https://moneypuck.com/data.htm): shots and player totals. Free for non-commercial use with credit.
- [SportsDataverse](https://sportsdataverse.org): shifts, play-by-play, schedules, box scores, injuries and player careers, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Changed and combined here.

Keep any use of this project non-commercial and keep both credits. Not connected to the NHL, its teams or its players. Not betting advice.