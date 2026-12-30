"""Who is likely to play, and what that lineup is worth. Used by predict.py for games in the next few days, and by project.py.
A lineup is worth its players' ratings at their recent minutes, scaled so every team fills a normal game. Missing places go to spare
players. For games already played it is who dressed. For coming games it is the last lineup without anyone on the injury report.
Return dates on the report run early: only 3 in 10 players were back by then, and the typical return came 8 days later. So nobody is
put back in a lineup because of one, and projections add the 8 days."""
import unicodedata
import numpy as np, pandas as pd
SIT = ['evh', 'pph', 'pkh']; SPOTS = {True: 12, False: 6}; SPARE = {True: np.array([8.5, .2, .2]) / 60, False: np.array([13, .2, .2]) / 60}; LATE = 8; AHEAD = 3


def key(s):
    return ''.join(c for c in unicodedata.normalize('NFD', str(s)) if not unicodedata.combining(c)).lower().replace('.', '').replace('-', ' ')


class Season:
    """Ratings, and minutes as they build up during a season."""
    def __init__(self, U, rate, before):
        """U: minutes by player and game. rate: ev, pp, pk, any (per hour) and F for each player. before: last season's minutes a game."""
        self.rate = self.table(rate); self.before = {p: np.array(h) for p, *h in before[SIT].itertuples()}; self.log = {}; self.last = {}; self.seen = {}; self.low = {}
        F = U.playerId.map(rate.F).astype(bool); self.usual = {f: U[F == f].groupby(['team', 'gi'])[SIT].sum().mean().values for f in (True, False)}; n = U.groupby('playerId').gi.transform('size')
        for f in (True, False):
            q = U[(F == f) & (n < 20)]; self.low[f] = np.average(q.playerId.map(rate.ev), weights=q.evh) if len(q) else 0.

    @staticmethod
    def table(rate):
        return {p: (np.array([a + d, b + d, c + d]), bool(f)) for p, a, b, c, d, f in rate[['ev', 'pp', 'pk', 'any', 'F']].itertuples()}

    def minutes(self, p):
        h = self.log.get(p, [])[-10:]; b = self.before.get(p); b = np.array([9 if self.rate[p][1] else 13, 0, 0]) / 60 if b is None else b; return (np.sum(h, axis=0) + 2 * b) / (len(h) + 2)

    def worth(self, who):
        v = 0.; q = [(self.minutes(p), *self.rate[p]) for p in who if p in self.rate]
        for f, n in SPOTS.items():
            a = sorted([(m, r) for m, r, g in q if g == f], key=lambda z: -z[0][0])[:n + 1]; short = max(n - len(a), 0); H = np.array([m for m, _ in a] + [SPARE[f]] * short); r = np.array([r for _, r in a] + [np.r_[self.low[f], 0, 0]] * short); v += (H * r * (self.usual[f] / np.maximum(H.sum(0), 1e-9))).sum()
        return v

    def play(self, team, date, who, mins):
        """Record a finished game."""
        for p, h in zip(who, mins): self.log.setdefault(p, []).append(h); self.seen[p] = date
        self.last[team] = list(who)

    def expect(self, team, out):
        """The last lineup without players on the injury report, unless they have played since they were put on it."""
        return [p for p in self.last[team] if p not in out or out[p] < self.seen[p]]


def report(path, ids):
    """The latest injury report: its day, and {player: day of the injury}. ids: names to player ids."""
    i = pd.read_parquet(path); day = i.as_of_date.max(); i = i[i.as_of_date == day]; i = i.assign(id=i.athlete_display_name.map(key).map(ids), d=pd.to_datetime(i.injury_date.astype(str).str[:10])).dropna(subset=['id']).sort_values('d'); return pd.Timestamp(day), {int(p): d for p, d in zip(i.id, i.d)}
