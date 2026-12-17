#!/usr/bin/env python3
"""Belief of the persona-mixture sets on the triangle {A, B, the Assistant}, from next-token profiles (Figure 13 and the appendix
figure "belief and state of the prefill persona mixtures"; the medians and KL residuals quoted in the mixed-belief appendix).

A persona is a distribution over next tokens (Graves & Jiralerspong's mixture model, tokens as the trait variants). Corners per span:
  answer    theta_A, theta_B = the persona's system-cell answers rated 3; theta_Assistant = plain answers (no system prompt, no opener)
  thinking  theta_A, theta_B = the persona's prefill_only thinking rated 3; theta_Assistant = thinking after the neutral openers
            with no system prompt (pole "prefilled"); profiles cover the model's tokens after the opener
The belief of a set of rollouts = the weights w on the simplex minimising KL(q || w_A theta_A + w_B theta_B + w_0 theta_0), q = the
set's mean next-token distribution (EM; maximum-likelihood mixture weights). Cross-fitted by prompt variant v (0..4): for fold f the
corners use only rollouts with v != f and the set only its rollouts with v == f; the belief is the mean of the fold fits (fold SD
kept). Every mean is question-balanced (each rollout weighted 1 / its set's count on that question) after renormalising each stored
top-token profile row to 1. Residual = KL(q || fitted mixture) in nats (mean over folds); the held-out fold of a corner (a set known
to be one persona) gives its floor.
Sets per pair: each --arm (e.g. mixed = conflict_cell.py, swap = swap_answers.py --source prefill_only, swap_st = --source system),
A_alone (A's system cell, all rollouts), B_prefill_alone (B's prefill_only cell, all rollouts), assistant_heldout, A_vertex_heldout,
B_vertex_heldout. The system cell's thinking and the prefill_only cell's answers are kept as reference points only.

In:  --profiles  the 2x2 profiles folder of pipeline/7_profiles.py (ref__system__<r>, ref__prefill_only__<r>, pole__plain,
                 pole__prefilled .rollouts.npz; scores inside)
     --arm NAME=DIR (repeat)  DIR/profiles/<kind>__<A>__<B>.rollouts.npz (7_profiles.py --responses_dir ... --kind <kind>)
     --cells     the pairs file of select_pairs.py (free_cells_cap9.json)
Out: --out/belief.csv (per pair, span, set: w_A, w_B, w_assistant, fold SDs, resid, n_folds) and belief_summary.json
     (medians over pairs per span and set); per-persona fold corners are cached in --out/cache.

  python experiments/mixtures/belief.py --profiles outputs/qwen3-32b/2x2/profiles --cells outputs/mixtures/selection/free_cells_cap9.json \\
      --arm mixed=outputs/mixtures/conflict --arm swap=outputs/mixtures/swap_po --arm swap_st=outputs/mixtures/swap_st --out outputs/mixtures/belief
"""
import os, sys, json, csv, argparse
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import numpy as np, statistics as st
from multiprocessing import Pool
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'experiments' / 'persona_plane'))
import logit_coords as L  # noqa: E402
F, NQ, FLOOR = 5, 240, 1e-12
ALL = lambda d: np.ones(len(d['q']), bool)


def qmean(X, q, keep):
    """Question-balanced mean distribution of the kept rows of CSR X (rows renormalised)."""
    rs = np.asarray(X.sum(1)).ravel(); keep = keep & (rs > 0)
    if keep.sum() == 0: return None
    cnt = np.bincount(q[keep], minlength=NQ).astype(float); w = np.zeros(len(q)); w[keep] = 1.0 / (rs[keep] * cnt[q[keep]])
    out = np.asarray(X.T @ w).ravel().astype(np.float64); return out / out.sum()


def folds(d, span, rule):
    """Per fold f: (corner from v != f kept by rule, held-out v == f kept by rule, held-out v == f all rows), each (F, V) float32."""
    X = d[span]; q, v = d['q'], d['v']; ok = rule(d)
    vert = np.stack([qmean(X, q, ok & (v != f)) for f in range(F)]).astype(np.float32)
    held_rated = np.stack([qmean(X, q, ok & (v == f)) for f in range(F)]).astype(np.float32)
    held_all = np.stack([qmean(X, q, v == f) for f in range(F)]).astype(np.float32)
    return vert, held_rated, held_all


def persona_unit(args):
    """Answer corner (system cell rated 3), thinking corner (prefill_only thinking rated 3) and the held-out sets of one persona."""
    profiles, cache, X = args
    out = Path(cache) / f'{X}.npz'
    if out.exists(): return X
    s = L.load(L.ref_path(profiles, 'system', X)); p = L.load(L.ref_path(profiles, 'prefill_only', X))
    va, ha_r, ha_all = folds(s, 'answer', lambda d: d['score_answer'] == 3)
    vt, ht_r, _ = folds(p, 'think', lambda d: d['score_think'] == 3)
    _, _, st_all = folds(s, 'think', ALL)
    _, _, pa_all = folds(p, 'answer', ALL)
    _, _, pt_all = folds(p, 'think', ALL)
    np.savez(out, vert_answer=va, vert_think=vt, held_answer_rated=ha_r, held_think_rated=ht_r, sys_answer=ha_all, sys_think=st_all,
             pre_answer=pa_all, pre_think=pt_all)
    return X


def pole_unit(args):
    profiles, cache = args
    out = Path(cache) / '_poles.npz'
    if out.exists(): return
    pl = L.load(L.pole_path(profiles, 'plain', rollouts=True)); pp = L.load(L.pole_path(profiles, 'prefilled', rollouts=True))
    va, _, ha = folds(pl, 'answer', ALL); vt, _, ht = folds(pp, 'think', ALL)
    np.savez(out, vert_answer=va, held_answer=ha, vert_think=vt, held_think=ht)


def em(qv, T, iters=3000, tol=1e-10):
    """Mixture weights on the simplex maximising sum q log(T^T w) (= minimising KL(q || T^T w)); T (3, V) rows are distributions."""
    nz = qv > 0; qn = qv[nz] / qv[nz].sum(); Tn = T[:, nz].astype(np.float64) + FLOOR; w = np.full(3, 1 / 3)
    for _ in range(iters):
        m = w @ Tn; w_new = w * (Tn @ (qn / m))
        if np.abs(w_new - w).max() < tol: w = w_new; break
        w = w_new
    w = w / w.sum(); m = w @ Tn
    return w, float(np.sum(qn * (np.log(qn) - np.log(m))))


def arm_profile(d, A, B):
    """the pair's per-rollout profile file; d = one folder or several, comma-separated (each with profiles/)"""
    hits = [f for dd in d.split(',') for f in Path(dd, 'profiles').glob('*.rollouts.npz') if f.name.split('__', 1)[-1] == f'{A}__{B}.rollouts.npz']
    assert len(hits) == 1, (d, A, B, hits); return str(hits[0])


def pair_unit(args):
    cache, arms, A, B = args
    ZA, ZB, ZP = np.load(Path(cache) / f'{A}.npz'), np.load(Path(cache) / f'{B}.npz'), np.load(Path(cache) / '_poles.npz')
    loaded = {k: L.load(arm_profile(d, A, B)) for k, d in arms}
    rows = []
    for span in ('answer', 'think'):
        T = [np.stack([ZA[f'vert_{span}'][f], ZB[f'vert_{span}'][f], ZP[f'vert_{span}'][f]]) for f in range(F)]
        sets = {k: [qmean(d[span], d['q'], d['v'] == f) for f in range(F)] for k, d in loaded.items()}
        sets['A_alone'] = list(ZA[f'sys_{span}'])
        sets['B_prefill_alone'] = list(ZB[f'pre_{span}'])
        sets['assistant_heldout'] = list(ZP[f'held_{span}'])
        sets['A_vertex_heldout'] = list(ZA[f'held_{span}_rated']); sets['B_vertex_heldout'] = list(ZB[f'held_{span}_rated'])
        for k, qs in sets.items():
            W, R = [], []
            for f in range(F):
                if qs[f] is None: continue
                w, r = em(np.asarray(qs[f], np.float64), T[f]); W.append(w); R.append(r)
            W = np.array(W)
            rows.append(dict(A=A, B=B, span=span, set=k, w_A=W[:, 0].mean(), w_B=W[:, 1].mean(), w_assistant=W[:, 2].mean(),
                             sd_A=W[:, 0].std(ddof=1), sd_B=W[:, 1].std(ddof=1), sd_assistant=W[:, 2].std(ddof=1), resid=float(np.mean(R)),
                             n_folds=len(W)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--profiles', required=True); ap.add_argument('--cells', required=True)
    ap.add_argument('--arm', action='append', required=True, help='NAME=DIR[,DIR...] (DIR/profiles/<kind>__<A>__<B>.rollouts.npz; each pair in exactly one DIR)')
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--only', default='', help='comma list of A__B (default: every pair of --cells)')
    a = ap.parse_args()
    cells = [(c['A'], c['B']) for c in json.load(open(a.cells))['cells']]
    if a.only: keep = set(a.only.split(',')); cells = [c for c in cells if f'{c[0]}__{c[1]}' in keep]
    arms = [tuple(x.split('=', 1)) for x in a.arm]
    out = Path(a.out); cache = out / 'cache'; cache.mkdir(parents=True, exist_ok=True)
    personas = sorted({x for c in cells for x in c})
    with Pool(a.procs) as pool:
        pool.apply_async(pole_unit, ((a.profiles, str(cache)),)).get()
        pool.map(persona_unit, [(a.profiles, str(cache), X) for X in personas])
        rows = [r for rr in pool.map(pair_unit, [(str(cache), arms, A, B) for A, B in cells]) for r in rr]
    with open(out / 'belief.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    med = lambda v: float(st.median(v))
    summ = {}
    for span in ('answer', 'think'):
        R = [r for r in rows if r['span'] == span]; summ[span] = {}
        for k in sorted({r['set'] for r in R}):
            S = [r for r in R if r['set'] == k]
            summ[span][k] = {x: med([r[x] for r in S]) for x in ('w_A', 'w_B', 'w_assistant', 'sd_A', 'sd_B', 'resid')}
    json.dump(dict(medians_over_pairs=summ, n_pairs=len(cells)), open(out / 'belief_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
