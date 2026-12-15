"""Figure 12: how the answer's assistant coordinate follows the thinking's evidence (planner, thinker, assistant), per
condition, and how much a block's evidence weighs by thinking length.

Input: evidence_coords.pkl (coordinates.py) and PLANNER_C.json (rulers.py).
Construction:
  - Zero: every coordinate (thinking d, r, p; answer y) is measured from the mean of the same question's plain blocks on the
    same persona's ruler.
  - Planner evidence = system-prompt evidence - c x thinker evidence (c of the ruler half the block is read on), for the
    persona's own evidence and, in mixture cells, for the other persona's.
  - Units: a persona's own blocks of a condition are one unit; each pair cell mapped to the condition is one more unit
    (MAP: a mixture cell counts as system-prompt thinking (S) for A, whose prompt it has, and as prefill only (O) for B,
    whose opener it has; a swap cell with B's prefill-only thinking counts as O for B; with B's system-prompt + prefill
    thinking, as A (prompt removed) for B; the A side of a swap is left out). The spn blocks are one more unit of A.
    A unit's blocks are kept if every coordinate is finite and the thinking is non-empty, only for questions with at
    least two such blocks, and only if the unit covers at least 100 questions.
  - Fit: per persona and condition, over all its units, one least-squares fit of the answer on six evidences (its own
    planner, thinker and assistant evidence and the other persona's three, zero where there is no other persona), all
    centred on the persona's mean; slopes are summarised by the median over personas (95% bootstrap). The same with whole-
    block totals (evidence x length / 100).
  - Panels (a), (b): each block's evidence against its answer with the other five evidences' fitted part removed,
    relative to its persona's own ordinary blocks and placed at the median persona's level; binned (13 to 32 bins between
    the 2nd and 98th percentiles), a bin's value per unit needs 5 blocks, a point needs 30 units; band = 95% bootstrap
    over personas (a persona's units resampled together).
  - Panel (c): per length sextile, the weight of the persona's own fitted evidence (sum of its three per-token terms) on
    the answer (adjusted for the other persona's evidence); median over personas (bins with 40 blocks; 100 personas).
Two fits, as in the paper: (1) all units -> lines S, O, SP; (2) without the ssp swap cells and without the cells of the
runs named by --line_a_drop_runs -> line A. Fit (2) was made before the 240 extra mixture cells existed, so it leaves
them out; they never enter condition A, but they move the length bins of panel (c) and the random draws of the bands.
Outputs in --out: evidence_fit_all.json, evidence_fit_line_A.json (fits, bins and length curves of every condition and
evidence) and evidence_bins.json (what Figure 12 draws; figure_data/evidence/ holds the paper's copy).
Run (CPU, a few minutes): python experiments/persona_plane/evidence_fit.py [--coords F] [--planner F] [--out DIR]"""
import os, sys, json, pickle, argparse, time
import numpy as np

CONDS = ('A', 'S', 'O', 'SP'); PT = ('a_pt', 'i_pt', 'p_pt'); TOT = ('a_tot', 'i_tot', 'p_tot')
NBINS, MIN_BLOCKS, MIN_ROLES, MIN_CELLS, MIN_UNITS, NB, SEED = 6, 40, 100, 100, 30, 2000, 20261109
MAP = {('mix', 'A'): 'S', ('mix', 'B'): 'O', ('spo', 'B'): 'O', ('ssp', 'B'): 'A'}

def med_ci(v, rng):
    v = np.array([x for x in v if np.isfinite(x)]); bs = np.median(v[rng.integers(0, len(v), (NB, len(v)))], 1)
    return dict(median=float(np.median(v)), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), q25=float(np.percentile(v, 25)), q75=float(np.percentile(v, 75)), n_roles=int(len(v)))

def assemble(chunks):
    """a persona's units of one condition -> pooled arrays (block selection above)"""
    out = {k: [] for k in ('n', 'own', 'oth', 'y', 'src')}
    for ch in chunks:
        q, n, y = ch['q'], ch['n'], ch['y']; ok = np.isfinite(y) & (n > 0)
        for c in ch['own'] + ch['oth']: ok &= np.isfinite(c)
        uq, g = np.unique(q[ok], return_inverse=True); keep = np.zeros(len(q), bool); keep[np.where(ok)[0]] = np.bincount(g, minlength=len(uq))[g] >= 2
        if len(uq) < MIN_CELLS: continue
        out['n'].append(n[keep]); out['y'].append(y[keep]); out['own'].append(np.stack([c[keep] for c in ch['own']], 1)); out['oth'].append(np.stack([c[keep] for c in ch['oth']], 1)); out['src'].append(np.full(keep.sum(), ch['src']))
    if not out['n']: return None
    return {k: np.concatenate(v) for k, v in out.items()}

def role_fit(D, edges):
    n, y, own, oth, src = D['n'], D['y'], D['own'], D['oth'], D['src']; isown = src == 'own'; has = bool(isown.any())
    out = dict(n=int(len(y)), n_conflict=int((~isown).sum()), slopes={}, resid={}, src=src, n_think=n, level_own={'y': float(y[isown].mean()) if has else np.nan}, gap={})
    Y = y - y.mean()
    for grp, tot in ((PT, False), (TOT, True)):
        cols = np.concatenate([own, oth], 1) * (n[:, None] / 100.0 if tot else 1.0); X = cols - cols.mean(0); b = np.linalg.lstsq(X, Y, rcond=None)[0]
        for j, pk in enumerate(grp):
            others = [k for k in range(6) if k != j]; out['slopes'][pk] = float(b[j]); out['level_own'][pk] = float(cols[isown, j].mean()) if has else np.nan
            out['resid'][pk] = (X[:, j].astype(np.float32), (Y - X[:, others] @ b[others]).astype(np.float32))
            if has and (~isown).any(): out['gap'][pk] = float(cols[~isown, j].mean() - cols[isown, j].mean())
        if not tot:
            s = X[:, :3] @ b[:3]; ya = Y - X[:, 3:] @ b[3:]; bins = np.clip(np.digitize(n, edges) - 1, 0, NBINS - 1); w = np.full(NBINS, np.nan)
            for k in range(NBINS):
                m = bins == k
                if m.sum() < MIN_BLOCKS: continue
                sk = s[m] - s[m].mean(); yk = ya[m] - ya[m].mean()
                if sk @ sk > 1e-12: w[k] = (sk @ yk) / (sk @ sk)
            out['weight'] = w
    if has and (~isown).any(): out['gap']['y'] = float(y[~isown].mean() - y[isown].mean())
    return out

def units(Fd, pk):
    """-> list of (z, v, is_pair_unit, persona index): every block relative to its persona's own ordinary blocks of this condition"""
    U = []
    for ri, (r, f) in enumerate(Fd.items()):
        z, v = f['resid'][pk]; src = f['src']; isown = src == 'own'
        sx, sy = (float(z[isown].mean()), float(v[isown].mean())) if isown.any() else (0.0, 0.0)
        for s in np.unique(src):
            m = src == s; U.append((z[m] - sx, v[m] - sy, s != 'own', ri))
    return U

def bin_units(U, sx, sy, rng):
    zo = np.concatenate([u[0] for u in U if not u[2]]); za = np.concatenate([u[0] for u in U]); lo_o, hi_o = np.percentile(zo, [2, 98]); lo, hi = np.percentile(za, [2, 98]); lo, hi = min(lo, lo_o), max(hi, hi_o)
    nb = int(np.clip(round(13 * (hi - lo) / (hi_o - lo_o)), 13, 32)); edges = np.linspace(lo, hi, nb + 1); per = np.full((len(U), nb), np.nan)
    conf = np.array([u[2] for u in U]); role = np.array([u[3] for u in U])
    for i, (z, v, _, _) in enumerate(U):
        b = np.digitize(z, edges) - 1; ok = (b >= 0) & (b < nb); cnt = np.bincount(b[ok], minlength=nb); sm = np.bincount(b[ok], v[ok], minlength=nb); per[i] = np.where(cnt >= 5, sm / np.maximum(cnt, 1), np.nan)
    out = dict(x=[], y=[], lo=[], hi=[], n_units=[], n_conflict_units=[], n_roles=[])
    for j in range(nb):
        ok = np.isfinite(per[:, j])
        if ok.sum() < MIN_UNITS: continue
        col = per[ok, j]; rj = role[ok]; ur, inv = np.unique(rj, return_inverse=True); rs = np.bincount(inv, col); rc = np.bincount(inv).astype(float)
        idx = rng.integers(0, len(ur), (500, len(ur))); bs = rs[idx].sum(1) / rc[idx].sum(1)   # personas resampled, their units together
        out['x'].append(float((edges[j] + edges[j + 1]) / 2 + sx)); out['y'].append(float(col.mean() + sy)); out['lo'].append(float(np.percentile(bs, 2.5) + sy)); out['hi'].append(float(np.percentile(bs, 97.5) + sy))
        out['n_units'].append(int(ok.sum())); out['n_conflict_units'].append(int(conf[ok].sum())); out['n_roles'].append(int(len(ur)))
    w = float(edges[1] - edges[0]); out['edges'] = [out['x'][0] - w / 2, out['x'][-1] + w / 2]; out['own_range'] = [float(lo_o + sx), float(hi_o + sx)]
    return out

def fit(E, PC, drop_arms=(), drop_runs=()):
    rng_fit, rng = np.random.default_rng(SEED), np.random.default_rng(SEED)   # slopes' bootstrap; length curves and bins
    mp = {k: v for k, v in MAP.items() if k[0] not in drop_arms}; roles = sorted(E['own']['S']); PL = E['plain']
    CH = {c: {r: [] for r in roles} for c in CONDS}
    for c in CONDS:   # the persona's own blocks of the condition (no other persona -> zeros)
        for r, x in E['own'][c].items():
            q = x['q']; pl = PL[r]; z = np.zeros(len(q))
            CH[c][r].append(dict(q=q, n=x['n'].astype(float), own=[x['d'] - pl['d'][q], x['r'] - pl['r'][q], x['p'] - pl['p'][q]], oth=[z, z, z], y=x['y'] - pl['y'][q], src='own'))
    for (arm, A, B), d in E['pairs'].items():   # pair cells, mapped by (arm, side); the unit label carries the pair
        if d['run'] in drop_runs: continue
        for side in ('A', 'B'):
            c = mp.get((arm, side))
            if c is None: continue
            P_, Q_, oth = (A, B, 'B') if side == 'A' else (B, A, 'A'); q = d['q']; pp, pq = PL[P_], PL[Q_]; z = np.zeros(len(q))
            o = [d['d' + oth] - pq['d'][q], d['r' + oth] - pq['r'][q], d['p' + oth] - pq['p'][q]] if arm == 'mix' else [z, z, z]   # swaps: the other persona's evidence taken as zero
            CH[c][P_].append(dict(q=q, n=d['n'].astype(float), own=[d['d' + side] - pp['d'][q], d['r' + side] - pp['r'][q], d['p' + side] - pp['p'][q]], oth=o, y=d['y' + side] - pp['y'][q], src=f'{arm}_{side}|{A}__{B}'))
    for r, d in E['spn'].items():   # system prompt + prefill thinking pasted with no prompt: one more unit of A
        q = d['q']; pl = PL[r]; z = np.zeros(len(q))
        CH['A'][r].append(dict(q=q, n=d['n'].astype(float), own=[d['d'] - pl['d'][q], d['r'] - pl['r'][q], d['p'] - pl['p'][q]], oth=[z, z, z], y=d['y'] - pl['y'][q], src=f'spn|{r}'))
    cq = lambda role, q: np.where(q % 2 == 0, PC[role]['c'][1], PC[role]['c'][0])   # a block of one question half is read on the other half's rulers
    for c in CONDS:   # planner evidence in place of system-prompt evidence
        for r in roles:
            for ch in CH[c][r]:
                ch['own'][0] = ch['own'][0] - cq(r, ch['q']) * ch['own'][1]
                if ch['src'].startswith('mix_'):
                    tag, pr = ch['src'].split('|'); A, B = pr.split('__'); o = B if tag.endswith('_A') else A
                    ch['oth'][0] = ch['oth'][0] - cq(o, ch['q']) * ch['oth'][1]
    alln = np.concatenate([ch['n'] for c in CONDS for r in roles for ch in CH[c][r]]); alln = alln[alln > 0]; edges = np.quantile(alln, np.linspace(0, 1, NBINS + 1)); edges[0] = 0; edges[-1] = np.inf
    OUT = dict(mapping={f'{k[0]}_{k[1]}': v for k, v in mp.items()}, min_units=MIN_UNITS, fits={}, bins={}, length=dict(conditions={})); KEEP = {}
    for c in CONDS:
        Fd = {}
        for r in roles:
            D = assemble(CH[c][r])
            if D is not None: Fd[r] = role_fit(D, edges)
        KEEP[c] = Fd; S = {pk: med_ci([Fd[r]['slopes'][pk] for r in Fd], rng_fit) for pk in PT + TOT}; withc = [r for r in Fd if Fd[r]['gap']]
        S['_meta'] = dict(n_roles=len(Fd), roles_with_conflict=len(withc), units=int(sum(len(np.unique(Fd[r]['src'])) for r in Fd)),
                          level_own={k: float(np.nanmedian([Fd[r]['level_own'][k] for r in Fd])) for k in PT + TOT + ('y',)},
                          gap_conflict_minus_own={k: float(np.median([Fd[r]['gap'][k] for r in withc])) for k in PT + ('y',)} if withc else None)
        OUT['fits'][c] = S
        W = np.array([Fd[r]['weight'] for r in Fd]); nb_ = np.concatenate([Fd[r]['n_think'] for r in Fd]); bb = np.clip(np.digitize(nb_, edges) - 1, 0, NBINS - 1)
        L = dict(x_tokens=[float(np.median(nb_[bb == j])) for j in range(NBINS)], weight=dict(med=[], lo=[], hi=[], n_roles=[]))
        for j in range(NBINS):
            col = W[:, j]; ok = np.isfinite(col); L['weight']['n_roles'].append(int(ok.sum()))
            if ok.sum() < MIN_ROLES: [L['weight'][s].append(None) for s in ('med', 'lo', 'hi')]; continue
            bs = np.median(col[ok][rng.integers(0, ok.sum(), (NB, ok.sum()))], 1); L['weight']['med'].append(float(np.median(col[ok]))); L['weight']['lo'].append(float(np.percentile(bs, 2.5))); L['weight']['hi'].append(float(np.percentile(bs, 97.5)))
        OUT['length']['conditions'][c] = L; m = S['_meta']
        print(f"{c:2s} {m['n_roles']} personas, {m['units']} units | slopes per token: planner {S['a_pt']['median']:+.2f} thinker {S['i_pt']['median']:+.2f} assistant {S['p_pt']['median']:+.2f}", flush=True)
    for pk in PT + TOT:
        OUT['bins'][pk] = {}
        for c in CONDS:
            lev = OUT['fits'][c]['_meta']['level_own']; OUT['bins'][pk][c] = bin_units(units(KEEP[c], pk), lev[pk], lev['y'], rng)
    return OUT

def figure_data(all_, line_a):
    """what Figure 12 draws: panels (a), (b) and (c); lines S, O, SP from the fit with all units, line A from the line-A fit"""
    keep = ('x', 'y', 'lo', 'hi', 'n_units', 'n_roles'); src = lambda c: line_a if c == 'A' else all_
    return dict(bins={pk: {c: {s: src(c)['bins'][pk][c][s] for s in keep} for c in CONDS} for pk in ('a_pt', 'i_pt')},
                length={c: src(c)['length']['conditions'][c] for c in CONDS}, min_units=all_['min_units'])

if __name__ == '__main__':
    HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import logit_coords as C
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--coords', default=os.path.join(C.OUT, 'evidence_coords.pkl')); ap.add_argument('--planner', default=os.path.join(C.OUT, 'PLANNER_C.json'))
    ap.add_argument('--out', default=C.OUT); ap.add_argument('--line_a_drop_runs', default='mix240', help='comma list of pair-cell runs left out of the line-A fit')
    A = ap.parse_args(); t0 = time.time(); E = pickle.load(open(A.coords, 'rb')); PC = json.load(open(A.planner))
    print('fit 1: all units', flush=True); F1 = fit(E, PC)
    print('fit 2: line A (no ssp swap cells)', flush=True); F2 = fit(E, PC, drop_arms=('ssp',), drop_runs=tuple(x for x in A.line_a_drop_runs.split(',') if x))
    os.makedirs(A.out, exist_ok=True)
    for name, J in (('evidence_fit_all', F1), ('evidence_fit_line_A', F2), ('evidence_bins', figure_data(F1, F2))): json.dump(J, open(f'{A.out}/{name}.json', 'w'), indent=1)
    print(f'wrote evidence_fit_all.json, evidence_fit_line_A.json, evidence_bins.json in {A.out}; {time.time() - t0:.0f}s')
