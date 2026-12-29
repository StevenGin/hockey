"""Player value in expected goals, from every stretch of play with both goalies in (see presence.py).
Expected-goal rate of the attacking team = manpower + score + home ice + time on shift + minutes played that night
                                          + each attacker's offense - each defender's defense.
Everyone on the ice is rated at once. Four ratings per skater: even-strength offense and defense (5v5, 4v4, 3v3),
power-play offense, and penalty-kill defense. fit(D, Y, p) uses season Y and the four before it, nothing later (signals.py: longer memory predicted better)."""
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
import model as M

STATES = {(5, 5): 0, (4, 4): 1, (3, 3): 2, (5, 4): 3, (5, 3): 4, (4, 3): 5, (4, 5): 6, (3, 5): 7, (3, 4): 8}   # attackers, defenders
NT = 40
NS, NC = 9, 9 + 7 + 1 + 6 + 6 + 2 + 4 + 4     # controls: manpower, score, home, shift age attack, shift age defend, minutes so far (2), play before (4), back-to-backs and games in six days for each side (4)
SHIFTCOLS, BEFORE, REST = np.arange(17, 31), np.arange(31, 35), np.arange(35, 39)
Y_OF = {'moneypuck': 'x', 'own': 'o', 'flurry': 'f', 'goals': 'g'}
RINK = ('counts', 'xg')                                             # corrections for how buildings record events: 'counts', 'xg'
BLOCKS = ['ev_off', 'ev_def', 'pp_off', 'pk_def']
P = dict(lam_ev=20.0, lam_pp=15.0, lam_pk=15.0, lam_prior=200.0, prior='box', shift=True, before=False, faceoffs=False, y='flurry', stakes='none', extra=('hits', 'taken', 'blocks', 'takeaways', 'giveaways'), rest=False, back=4, decay={0: 1., 1: .8, 2: .65, 3: .5, 4: .4}, decay_ev={0: 1., 1: .5, 2: .25, 3: .125, 4: .0625}, fdecay=None, lam_team=50.0)      # before, faceoffs, stakes: tested, did not help. decay_ev: even strength fades faster (onice_lab.py); special teams need the longer memory


def win_chance(lead, left, rate=2.9):
    """Chance of winning from a lead with left seconds to go, both teams average (ties settled 50-50)."""
    if 'table' not in win_chance.__dict__:                  # every lead to 15 and every 10 seconds
        from scipy.stats import skellam
        L, m = np.arange(-15, 16)[:, None], np.maximum(np.arange(361) * 10, 1)[None, :] / 3600 * rate
        win_chance.table = 1 - skellam.cdf(-L, m, m) + .5 * skellam.pmf(-L, m, m)
    return win_chance.table[np.clip(np.asarray(lead).astype(int), -15, 15) + 15, np.clip(np.rint(np.asarray(left) / 10).astype(int), 0, 360)]


def stakes(score, start, kind):
    """How much a stretch counts. Based on the score and the clock when it starts, never on what happens in it."""
    if kind == 'none':
        return np.ones(len(score))
    left = np.where(start < 3600, 3600 - start, 300); wp = win_chance(score, left)
    if kind.startswith('decided'):                    # decided = one side at 97% or better; count that play this much
        return np.where(np.maximum(wp, 1 - wp) > .97, float(kind.split(':')[1]), 1.)
    lev = win_chance(score + 1, left) - win_chance(score - 1, left)      # what a goal either way would change
    return np.clip(lev / .25, .05, 4) ** float(kind.split(':')[1])


def rows(D, Y):
    """Sparse design for a season, two rows per stretch (each team attacking). Player columns: 4 blocks of len(ids)."""
    z = np.load(Path(D['root']) / f'data/clean/presence_{Y}.npz'); ids = np.unique(np.r_[z['ph'].ravel(), z['pa'].ravel()]); ids = ids[ids > 0]; n = len(ids)
    A, B = np.r_[z['ph'], z['pa']], np.r_[z['pa'], z['ph']]; na, nb = np.r_[z['nh'], z['na']].astype(int), np.r_[z['na'], z['nh']].astype(int)
    code = np.full((7, 7), -1); [code.__setitem__(k, v) for k, v in STATES.items()]; st = code[na, nb]
    m = len(st); ev = st <= 2; pp = (st >= 3) & (st <= 5); r = np.arange(m)
    R, C = [], []
    for Q, blk in ((A, np.where(ev, 0, np.where(pp, 2, -1))), (B, np.where(ev, 1, np.where(pp, 3, -1)))):
        ok = (Q > 0) & (blk[:, None] >= 0); rr, cc = np.nonzero(ok)
        R.append(rr); C.append(np.searchsorted(ids, Q[rr, cc]) + n * blk[rr])
    pl = sp.csr_matrix((np.ones(sum(map(len, R)), np.float32), (np.concatenate(R), np.concatenate(C))), (m, 4 * n))
    ld = np.r_[z['lead'], -z['lead']] + 3; home = np.r_[np.ones(m // 2), np.zeros(m // 2)]
    c = np.zeros((m, NC), np.float32); ok = st >= 0; c[r[ok], st[ok]] = 1; c[r, 9 + ld] = 1; c[:, 16] = home
    c[:, 17:23] = np.r_[z['shh'], z['sha']]; c[:, 23:29] = np.r_[z['sha'], z['shh']]
    c[:, 29] = np.r_[z['mnh'], z['mna']] / 10; c[:, 30] = np.r_[z['mna'], z['mnh']] / 10
    w = np.r_[z['dur'], z['dur']] / 3600
    pz, pt = np.r_[z['prevz'], np.array([0, 2, 1])[z['prevz']]], np.r_[z['prevt'], z['prevt']]   # where the last play before this stretch was
    for i, (zone, lo, hi) in enumerate(((1, 0, 10), (2, 0, 10), (1, 10, 30), (2, 10, 30))):
        c[:, 31 + i] = (pz == zone) & (pt >= lo) & (pt < hi)
    f = Path(D['root']) / 'data/clean/_schedule.parquet'
    if f.exists():
        s = pd.read_parquet(f, columns=['season', 'gi', 'home', 'b2b', 'in6']); s = s[s.season == Y].set_index(['home', 'gi']).sort_index(); q = np.stack([s.loc[h, ['b2b', 'in6']].reindex(np.arange(z['game'].max() + 1)).fillna(0).values for h in (1, 0)]); g = z['game']
        c[:, 35:37] = np.r_[q[0][g], q[1][g]]; c[:, 37:39] = np.r_[q[1][g], q[0][g]]
    V = {}; adj = 1.                                    # some buildings record more chances than others (rinks.py)
    if 'xg' in D.get('rink', RINK):
        h = pd.read_parquet(Path(D['root']) / f'data/clean/presence_games_{Y}.parquet').home; q = pd.read_parquet(Path(D['root']) / 'data/clean/rinks.parquet'); adj = np.exp(-h.map(q[q.season == Y].set_index('home').xg).fillna(0).values)[z['game']]; adj = np.r_[adj, adj]
    for nm, q in Y_OF.items():                        # each season put on the scale of goals scored
        t = np.r_[z[q + 'h'], z[q + 'a']].astype(float) * (1. if nm == 'goals' else adj); V[nm] = t * (z['gh'].sum() + z['ga'].sum()) / t.sum()
    if D.get('team_fx'):                                 # test only: what the attacking and defending team do beyond their players
        gm = pd.read_parquet(Path(D['root']) / f'data/clean/presence_games_{Y}.parquet'); hi, ai = (gm[q].map(D['team_fx']).values[z['game']] for q in ('home', 'away')); tc = np.zeros((m, 2 * NT), np.float32); tc[r, np.r_[hi, ai]] = 1; tc[r, NT + np.r_[ai, hi]] = 1; c = np.hstack([c, tc])
    k = (st >= 0) & (w > 0)
    X = sp.hstack([pl, sp.csr_matrix(c)]).tocsr()[k]
    return dict(X=X, w=w[k], V={a: b[k] for a, b in V.items()}, game=np.r_[z['game'], z['game']][k], score=np.r_[z['score'], z['score']][k], start=np.r_[z['start'], z['start']][k], home=home[k], st=st[k], ids=ids)


def inverse(N):
    """Inverse of a table of sums that has overlapping columns. Directions with no information come out as rounding noise (under 1e-10 of the largest),
    not exactly zero, while real ones are above 1e-6. The noise is dropped, as dividing by it would give slightly different answers on every run."""
    return np.linalg.pinv(N, rcond=1e-8, hermitian=True)


def cross(D, Y, kind='none'):
    c = D.setdefault('_cross', {})
    if (Y, kind) not in c:
        r = rows(D, Y); X = r['X']; k = stakes(r['score'], r['start'], kind); k = k * r['w'].sum() / (k * r['w']).sum()   # same total time
        N = (X.T @ X.multiply((r['w'] * k)[:, None]).tocsr()).toarray()
        e = r['st'] <= 2; n = 4 * len(r['ids']); ix = np.r_[np.arange(n // 2), np.arange(n, X.shape[1])]; Xe = X[e][:, ix]; we = (r['w'] * k)[e]          # the even-strength part again on its own
        ev = dict(ix=ix, N=(Xe.T @ Xe.multiply(we[:, None]).tocsr()).toarray(), v={a: Xe.T @ (b * k)[e] for a, b in r['V'].items()}, yy={a: float((b ** 2 / r['w'] * k)[e].sum()) for a, b in r['V'].items()}, m=int(e.sum()))
        c[Y, kind] = dict(ev=ev, ids=r['ids'], N=N, v={a: X.T @ (b * k) for a, b in r['V'].items()}, yy={a: float((b ** 2 / r['w'] * k).sum()) for a, b in r['V'].items()}, m=len(r['w']))
    return c[Y, kind]


def features(D, Y, ids, decay=None):
    """What usage and the player's own shots and passes say before looking at on-ice results, standardised by position."""
    sk = M.window(D['skaters'], Y, decay); sk = sk[sk.playerId.isin(ids)].copy(); fix = D.get('rink', RINK); kk = pd.read_parquet(Path(D['root']) / 'data/clean/rink_players.parquet').set_index(['playerId', 'season']) if fix else None
    for c, k in ((('I_F_xGoals', 'xg'),) if 'xg' in fix else ()) + ((('shotsBlockedByPlayer', 'blocks'), ('I_F_takeaways', 'takeaways'), ('I_F_giveaways', 'giveaways')) if 'counts' in fix else ()):
        sk[c] = sk[c] * kk['k_' + k].reindex(pd.MultiIndex.from_frame(sk[['playerId', 'season']])).fillna(1).values
    F = sk.sort_values('season').groupby('playerId').F.last().reindex(ids).fillna(True).values.astype(bool)
    gp = M.wsum(sk[sk.situation == 'all'], ['games_played']).games_played.reindex(ids).fillna(0).values
    out = {}
    for blk, sit in (('ev', '5on5'), ('pp', '5on4'), ('pk', '4on5')):
        s = M.wsum(sk[sk.situation == sit], ['icetime', 'I_F_xGoals', 'I_F_primaryAssists']).reindex(ids).fillna(0); h = s.icetime.values / 3600
        cols = []
        for num, den, k in ((h * 60, gp, 5.0), (s.I_F_xGoals.values, h, 5.0), (s.I_F_primaryAssists.values, h, 5.0)):
            q = np.zeros(len(ids))
            for f in (F, ~F):
                mean = num[f].sum() / den[f].sum()
                low = .5 * mean if den is gp else mean                       # few games: assume light use
                r = (num[f] + k * low) / (den[f] + k); q[f] = (r - mean) / r.std()
            cols.append(q)
        out[blk] = np.array(cols).T
    e = pd.read_parquet(Path(D['root']) / 'data/clean/extras.parquet'); e = M.wsum(M.window(e, Y, decay), ['fo_w', 'fo_l']).reindex(ids).fillna(0)
    h = M.wsum(sk[sk.situation == '5on5'], ['icetime']).icetime.reindex(ids).fillna(0).values / 3600
    fo = (e.fo_w - e.fo_l).values / (h + 5); out['fo'] = np.where(F, fo / fo[F].std(), 0)
    f = Path(D['root']) / 'data/clean/physical.parquet'                    # hits, blocks and the like, and games missed in spells of five or more (context.py)
    if f.exists():
        q = pd.read_parquet(f)
        if 'counts' in fix:
            k = kk.k_hits.reindex(pd.MultiIndex.from_frame(q[['playerId', 'season']])).fillna(1).values; q['hits'] = q.hits * k; q['taken'] = q.taken * k
        q = M.wsum(M.window(q, Y, decay), ['hits', 'taken', 'h', 'gone']).reindex(ids).fillna(0); a = M.wsum(sk[sk.situation == 'all'], ['icetime', 'shotsBlockedByPlayer', 'I_F_takeaways', 'I_F_giveaways']).reindex(ids).fillna(0); z = {}
        for nm, num, den in (('hits', q.hits, q.h), ('taken', q.taken, q.h), ('blocks', a.shotsBlockedByPlayer, a.icetime / 3600), ('takeaways', a.I_F_takeaways, a.icetime / 3600), ('giveaways', a.I_F_giveaways, a.icetime / 3600), ('missed', q.gone, gp + q.gone)):
            v = np.zeros(len(ids)); num, den = np.asarray(num, float), np.asarray(den, float)
            for g in (F, ~F):
                mean = num[g].sum() / max(den[g].sum(), 1e-9); r = (num[g] + 5 * mean) / (den[g] + 5); v[g] = (r - mean) / max(r.std(), 1e-9)
            z[nm] = v
        out['extra'] = z
    return F, out


def fit(D, Y, p=None, sd=False):
    p = {**P, **(p or {})}; S = {y: cross(D, y, p['stakes']) for y in range(max(Y - p['back'], 2009), Y + 1)}; NC = globals()['NC'] + (2 * NT if D.get('team_fx') else 0)
    ids = np.unique(np.concatenate([s['ids'] for s in S.values()])); n = len(ids); np_ = 4 * n
    F, f = features(D, Y, ids, p['fdecay']); take = {'none': [], 'toi': [0], 'box': [0, 1, 2]}[p['prior']]
    more = np.column_stack([f['extra'][k] for k in p['extra']]) if p['extra'] else np.zeros((n, 0))
    def prior(z, d, e=False):                                                    # position level, then features by position
        z = z[:, [0] if d and len(take) else take]
        c = [np.where(F, -.5, .5), z * F[:, None], z * ~F[:, None]]
        return np.column_stack(c + ([more * F[:, None], more * ~F[:, None]] if e and more.shape[1] else []) + ([f['fo']] if p['faceoffs'] and d < 2 else []))
    Z = [prior(f['ev'], 0, True), prior(f['ev'], 1, True), prior(f['pp'], 0), prior(f['pk'], 1)]
    T = sp.block_diag(Z).toarray(); b = T.shape[1]; K = np_ + NC * 1
    N = np.zeros((K, K)); v = np.zeros(K); yy = mm = 0
    for y, s in S.items():
        j = np.searchsorted(ids, s['ids']); ix = np.r_[np.concatenate([j + n * q for q in range(4)]), np_ + np.arange(NC)]; w = (p['decay'] or M.DECAY)[Y - y]
        N[np.ix_(ix, ix)] += w * s['N']; v[ix] += w * s['v'][p['y']]; yy += w * s['yy'][p['y']]; mm += w * s['m']
        if p['decay_ev']:
            e = s['ev']; je = ix[e['ix']]; x = p['decay_ev'][Y - y] - w; N[np.ix_(je, je)] += x * e['N']; v[je] += x * e['v'][p['y']]; yy += x * e['yy'][p['y']]; mm += x * e['m']
    for on, cols in ((p['shift'], SHIFTCOLS), (p['before'], BEFORE), (p['rest'], REST)):
        if not on:
            N[np_ + cols] = 0; N[:, np_ + cols] = 0; v[np_ + cols] = 0
    U = sp.vstack([sp.hstack([sp.eye(np_), sp.csr_matrix(T), sp.csr_matrix((np_, NC))]), sp.hstack([sp.csr_matrix((NC, np_ + b)), sp.eye(NC)])]).tocsr()
    A = U.T @ (U.T @ N).T; rhs = U.T @ v
    lam = np.r_[np.repeat([p['lam_ev'], p['lam_ev'], p['lam_pp'], p['lam_pk']], n), np.full(b, p['lam_prior']), np.full(globals()['NC'], .1), np.full(NC - globals()['NC'], p['lam_team'])]
    A = np.asarray(A); A[np.diag_indices_from(A)] += lam
    ch = cho_factor(A, lower=True, overwrite_a=not sd, check_finite=False); sol = cho_solve(ch, rhs, check_finite=False); beta = U @ sol
    # sign: defenders' columns raise the other team's rate, so good defense is the negative
    h = np.diag(N)[:np_].reshape(4, n)
    out = pd.DataFrame({k: beta[i * n:(i + 1) * n] * (-1 if 'def' in k else 1) for i, k in enumerate(BLOCKS)}, index=ids)
    for i, k in enumerate(BLOCKS):
        out['h_' + k] = h[i]
        out[k] -= np.average(out[k], weights=np.maximum(h[i], 1e-9))
    out['F'] = F; out.attrs['controls'] = beta[np_:]
    if sd:
        sig2 = max(yy - 2 * beta @ v + beta @ (N @ beta), 0) / mm
        inv = cho_solve(ch, np.eye(A.shape[0]), check_finite=False)
        Ut = U[:np_]; V = np.asarray((Ut @ inv @ Ut.T))
        d = np.diag(V).reshape(4, n)
        for i, k in enumerate(BLOCKS):
            out['sd_' + k] = np.sqrt(d[i] * sig2)
        out['sd_ev'] = np.sqrt(np.maximum(d[0] + d[1] + 2 * np.diag(V[:n, n:2 * n]), 0) * sig2)      # offense minus allowed
        out.attrs['sig2'] = sig2
    return out


def vector(out, ids, which=BLOCKS):
    """Ratings as model coefficients for the skaters of another season. Skaters without a history get the
    average of those with little ice time at their position."""
    b = []
    for k in BLOCKS:
        q = out[k] if k in which else out[k] * 0
        lo = q[out['h_ev_off'] < 15].mean()
        b.append(q.reindex(ids).fillna(0 if np.isnan(lo) else lo).values * (-1 if 'def' in k else 1))
    return np.concatenate(b)


def load(root):
    D = M.load(Path(root) / 'data/clean'); D['root'] = str(root); f = Path(root) / 'data/clean/rink_goalies.parquet'; D['g_rink'] = pd.read_parquet(f).set_index(['playerId', 'season']).k if f.exists() else None
    return D
