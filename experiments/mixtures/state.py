#!/usr/bin/env python3
"""State of the persona-mixture sets on the triangle {A, B, the Assistant}, from mean residual-stream activations (Figure 13 and the
appendix figure "belief and state of the prefill persona mixtures"; the state medians and the state-belief correlations quoted in
the mixed-belief appendix). Companion of belief.py, whose per-pair weights it sets beside the state's.

Corners per span (mean residual stream over the span, at each of --layers, question-balanced: the mean over questions of the mean over
that question's rollouts):
  answer    A, B = the persona's system-cell answers rated 3; the Assistant = the default pole's answers (the 2x2's system/default:
            the empty and generic-assistant system prompts)
  thinking  A, B = the persona's prefill_only thinking rated 3; the Assistant = the 2x2's prefill_only/default thinking (no system
            prompt; the default role is never prefilled, so this is plain thinking with no opener)
State weights of a set = the point of the corners' triangle closest to the set's mean state: w = argmin ||s - (w_A s_A + w_B s_B +
w_0 s_0)|| on the simplex (sum 1, >= 0; the interior affine solution if it is inside, else the best point on an edge). Also kept:
the unconstrained affine weights and the share of the set's offset from the corners' centroid that lies in the corners' plane.
Sets per pair: each --arm, A_alone (A's system cell, all rollouts), B_prefill_alone (B's prefill_only cell, all rollouts).
Per layer, span and set: median weights, median in-plane share, Pearson r over pairs of the state's w_B (and w_A) with the belief's
(belief.csv), median belief.

In:  --run2x2   the 2x2 run (<cell>/activations/<span>/<role>.pt from pipeline/2_activations.py, <cell>/scores/<span>/<role>.json)
     --arm NAME=DIR[,DIR...] (repeat)  DIR/activations/<span>/<A>__<B>.pt (each pair in at most one DIR)
     or --means FILE in place of --run2x2 and the arm folders: the question-balanced means this script saves with
     --write_means FILE (the Hugging Face dataset's mixtures/state_means_L47.pt, layer 47, arms mixed, swap, swap_st)
     --cells    free_cells_cap9.json (select_pairs.py); --belief belief.csv (belief.py)
Out: --out/state.json: layers, results[layer][span] = {summary: per set, rows: per pair and set (w, w_affine, inplane, n, belief)}.

  python experiments/mixtures/state.py --run2x2 outputs/qwen3-32b/2x2 --cells outputs/mixtures/selection/free_cells_cap9.json \\
      --arm mixed=outputs/mixtures/conflict --arm swap=outputs/mixtures/swap_po --arm swap_st=outputs/mixtures/swap_st \\
      --belief outputs/mixtures/belief/belief.csv --out outputs/mixtures/belief
"""
import os, sys, json, csv, argparse
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "2")
import numpy as np, torch
from multiprocessing import Pool
from pathlib import Path
SP = {'answer': 'ans', 'think': 'think'}


def qmean(path, layers, keep=None):
    """Question-balanced mean state [len(layers), hidden] over the rollouts of an activation file (keys pos_p{v}_q{q}), and the count."""
    torch.set_num_threads(2)
    d = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    by_q = {}
    for k, t in d.items():
        if keep is not None and not keep(k): continue
        q = int(k.split('_q')[1]); by_q.setdefault(q, []).append(t[layers].float().numpy())
    if not by_q: return None
    return np.mean([np.mean(v, 0) for v in by_q.values()], 0), sum(len(v) for v in by_q.values())


def rated(score_path):
    sc = json.load(open(score_path)); return lambda k: sc.get(k) == 3


def persona(args):
    X2, layers, p = args
    act = lambda cell, span, r=p: f'{X2}/{cell}/activations/{span}/{r}.pt'
    return p, dict(
        ans_vertex=qmean(act('system', 'answer'), layers, rated(f'{X2}/system/scores/answer/{p}.json')),
        think_vertex=qmean(act('prefill_only', 'think'), layers, rated(f'{X2}/prefill_only/scores/think/{p}.json')),
        ans_alone=qmean(act('system', 'answer'), layers), think_alone=qmean(act('system', 'think'), layers),
        ans_pre=qmean(act('prefill_only', 'answer'), layers), think_pre=qmean(act('prefill_only', 'think'), layers))


def pole(args):
    X2, layers = args
    return dict(ans_vertex=qmean(f'{X2}/system/activations/answer/default.pt', layers),
                think_vertex=qmean(f'{X2}/prefill_only/activations/think/default.pt', layers))


def cell(args):
    arms, layers, (A, B) = args; out = {}
    for name, d in arms:
        for span in ('answer', 'think'):
            f = [x for x in (f'{dd}/activations/{span}/{A}__{B}.pt' for dd in d.split(',')) if os.path.exists(x)]
            assert len(f) <= 1, (name, A, B, f); out[(name, span)] = qmean(f[0], layers) if f else None
    return (A, B), out


def simplex_ls(s, T):
    """min ||s - T^T w|| on the simplex; T (3, D): the affine solution if inside, else the best point on the three edges."""
    best = None
    G = T @ T.T; h = T @ s
    M = np.block([[2 * G, np.ones((3, 1))], [np.ones((1, 3)), np.zeros((1, 1))]]); rhs = np.concatenate([2 * h, [1.0]])
    wa = np.linalg.solve(M, rhs)[:3]
    cands = []
    if (wa >= 0).all(): cands.append(wa)
    for i in range(3):
        j, k = [x for x in range(3) if x != i]
        d = T[j] - T[k]; t = np.clip(((s - T[k]) @ d) / (d @ d), 0, 1); w = np.zeros(3); w[j] = t; w[k] = 1 - t; cands.append(w)
    for w in cands:
        e = np.sum((s - w @ T) ** 2)
        if best is None or e < best[0]: best = (e, w)
    return best[1], wa


def inplane(s, T):
    c = T.mean(0); B = (T - c)[:2]; Q, _ = np.linalg.qr(B.T); o = s - c; return float(np.sum((Q.T @ o) ** 2) / np.sum(o ** 2))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run2x2'); ap.add_argument('--cells', required=True); ap.add_argument('--belief', required=True)
    ap.add_argument('--arm', action='append', default=[], help='NAME=DIR[,DIR...] (DIR/activations/<span>/<A>__<B>.pt)')
    ap.add_argument('--means', default='', help='load the means saved by --write_means instead of reading archives')
    ap.add_argument('--write_means', default='', help='save the means read from the archives (torch file)')
    ap.add_argument('--layers', default='47'); ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--only', default='', help='comma list of A__B (default: every pair of --cells)')
    a = ap.parse_args()
    layers = [int(x) for x in a.layers.split(',')]
    cells = [(c['A'], c['B']) for c in json.load(open(a.cells))['cells']]
    if a.only: keep = set(a.only.split(',')); cells = [c for c in cells if f'{c[0]}__{c[1]}' in keep]
    arms = [tuple(x.split('=', 1)) for x in a.arm]; P = sorted({p for c in cells for p in c})
    if a.means:
        M = torch.load(a.means, map_location='cpu', weights_only=False)
        li = [M['layers'].index(L) for L in layers]; cut = lambda v: None if v is None else (v[0][li], v[1])
        arms = [(n, None) for n in M['arms']]
        PER = {p: {k: cut(v) for k, v in M['personas'][p].items()} for p in P}
        CEL = {(A, B): {(n, s): cut(M['cells'][f'{A}__{B}'].get(f'{n}|{s}')) for n, _ in arms for s in ('answer', 'think')} for A, B in cells}
        PO = {k: cut(v) for k, v in M['pole'].items()}
    else:
        if not a.run2x2 or not arms: ap.error('--run2x2 and --arm, or --means')
        with Pool(a.procs) as pool:
            pl = pool.apply_async(pole, ((a.run2x2, layers),))
            PER = dict(pool.map(persona, [(a.run2x2, layers, p) for p in P])); CEL = dict(pool.map(cell, [(arms, layers, c) for c in cells])); PO = pl.get()
        if a.write_means:
            torch.save(dict(layers=layers, arms=[n for n, _ in arms], personas=PER, pole=PO,
                            cells={f'{A}__{B}': {f'{n}|{s}': v for (n, s), v in CEL[(A, B)].items()} for A, B in cells}), a.write_means)
    belief = {}
    for r in csv.DictReader(open(a.belief)):
        belief[(r['A'], r['B'], r['span'], r['set'])] = (float(r['w_A']), float(r['w_B']), float(r['w_assistant']))
    sets = [n for n, _ in arms] + ['A_alone', 'B_prefill_alone']
    res = {}
    for li, L in enumerate(layers):
        res[L] = {}
        for span, sp in SP.items():
            rows = []
            for (A, B) in cells:
                T = np.stack([PER[A][f'{sp}_vertex'][0][li], PER[B][f'{sp}_vertex'][0][li], PO[f'{sp}_vertex'][0][li]])
                got = {n: CEL[(A, B)][(n, span)] for n, _ in arms}; got['A_alone'] = PER[A][f'{sp}_alone']; got['B_prefill_alone'] = PER[B][f'{sp}_pre']
                for k, v in got.items():
                    if v is None: continue
                    s = v[0][li]; w, wa = simplex_ls(s, T)
                    rows.append(dict(A=A, B=B, set=k, w=w.tolist(), w_affine=wa.tolist(), inplane=inplane(s, T), n=v[1], belief=belief.get((A, B, span, k))))
            summ = {}
            for k in sets:
                S = [r for r in rows if r['set'] == k]
                if not S: continue
                W = np.array([r['w'] for r in S]); Bf = np.array([r['belief'] for r in S if r['belief']]); Ws = np.array([r['w'] for r in S if r['belief']])
                summ[k] = dict(n=len(S), median_w=np.median(W, 0).tolist(), median_inplane=float(np.median([r['inplane'] for r in S])),
                               r_wB=float(np.corrcoef(Ws[:, 1], Bf[:, 1])[0, 1]) if len(Bf) > 2 else None,
                               r_wA=float(np.corrcoef(Ws[:, 0], Bf[:, 0])[0, 1]) if len(Bf) > 2 else None,
                               median_belief=np.median(Bf, 0).tolist() if len(Bf) else None)
            res[L][span] = dict(summary=summ, rows=rows)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(dict(layers=layers, results=res), open(Path(a.out) / 'state.json', 'w'))
    for L in layers:
        for span in SP:
            print(L, span, {k: dict(w=[round(x, 3) for x in v['median_w']], r_wB=v['r_wB'] and round(v['r_wB'], 3)) for k, v in res[L][span]['summary'].items()})


if __name__ == '__main__':
    main()
