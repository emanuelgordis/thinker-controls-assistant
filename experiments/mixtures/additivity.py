#!/usr/bin/env python3
"""Do the system prompt and the thinking add in log-odds? (appendix figure additivity_prior: figure_data/additivity_prior/pairs.csv)

For each ordered pair (A, B) of the 90 mixture pairs, four cells with the same thinking text per question:
  plain     no system prompt, plain thinking                              (the plain pole of the 2x2: prefill_only/default)
  prompt    A's system prompt + the same plain thinking pasted in          (think-swap arm B of A; swap_answers.py)
  thinking  B's system-cell thinking pasted in, no system prompt           (think-swap arm A of B)
  both      A's system prompt + B's system-cell thinking pasted in         (swap_st A__B)
Belief of a cell, per prompt variant f: the minimum-KL weights (A, B, the Assistant S) of the mixture of three references that best
reproduces the cell's question-balanced mean next-token distribution of the answers (SLSQP on the simplex; the solution is checked by
its directional derivatives). References: A's, B's and the "assistant" role's system-cell answers rated 3, from the other four
variants. Only rollouts present in all four cells with matching thinking (token hashes: plain = prompt cell, thinking = both = B's
system-cell thinking) and questions every reference covers are used. Each answer profile is renormalised to 1.
Pair table: the prediction from adding log-odds, per variant, h_k = prompt_k x thinking_k / plain_k for k in (A, B, S), renormalised;
every column is the mean over the five variants.

In:  --profiles (2x2 profiles of pipeline/7_profiles.py: ref__system__<role>, pole__plain), --arm_a / --arm_b (profiles ref__A<k>__<role>
     / ref__B<k>__<role> of the think-swap arms, 7_profiles.py --cell DIR/A<k>), --swap_st (profiles swap__<A>__<B>), --cells
     (free_cells_cap9.json)
Out: --out/fits.csv (per pair and variant: weights, KL and derivative gap per cell), --out/pairs.csv (columns A, B, plain_S,
     prompt_S, thinking_S, both_S, predicted_A, predicted_B, both_A, both_B), --out/summary.json (the numbers quoted in the text:
     medians over pairs, A's log-odds change against the Assistant from A's system prompt with plain thinking and with B's thinking
     (mean over variants, median over pairs), pairs where the change is larger with B's thinking, pairs where A's share with both
     cues is above the prediction and the median difference). --from_fits FITS only rebuilds the pair table and summary.

  python experiments/mixtures/additivity.py --profiles outputs/qwen3-32b/2x2/profiles --arm_a outputs/think_swap/profiles \\
      --arm_b outputs/think_swap/profiles --swap_st outputs/mixtures/swap_st/profiles --cells outputs/mixtures/selection/free_cells_cap9.json \\
      --out outputs/mixtures/additivity
"""
import argparse, csv, hashlib, json, sys
from collections import defaultdict
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'experiments' / 'persona_plane'))
import logit_coords as C  # noqa: E402
N = 1200; v = np.arange(N) // 240; q = np.arange(N) % 240
COLS = ['plain_S', 'prompt_S', 'thinking_S', 'both_S', 'predicted_A', 'predicted_B', 'both_A', 'both_B']
A_ = None  # parsed arguments, set in main (read by the pool workers through fork)


def read(*files):
    """answer profiles (rows renormalised) by slot k*240+q, answer-present mask, thinking-token hashes, answer rated 3"""
    mats = []; idx = []; think = np.zeros(N, 'S32'); rated = np.zeros(N, bool)
    for file in files:
        with np.load(file) as z:
            meta = json.loads(str(z['index']))
            mats.append(sparse.csr_matrix((z['answer_prof_vals'].astype(float), z['answer_prof_ids'], z['answer_prof_off']), shape=(len(meta), C.V)))
            tok = z['think_tok'].astype('<i4'); off = z['think_tok_off']
            for i, r in enumerate(meta):
                key = r['prompt_index'] * 240 + r['question_index']; idx.append(key)
                think[key] = hashlib.sha256(tok[off[i]:off[i + 1]]).digest(); rated[key] = r.get('score_answer') == 3
    assert len(idx) == len(set(idx)) and min(idx) >= 0 and max(idx) < N
    X = sparse.vstack(mats, format='csr')
    X = (sparse.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(N, len(idx))) @ X).tocsr()
    mass = np.array(X.sum(axis=1)).ravel()
    X.data /= np.repeat(np.where(mass > 0, mass, 1.), np.diff(X.indptr))
    return X, mass > 0, think, rated


@lru_cache(None)
def role(r): return read(C.ref_path(A_.profiles, 'system', r))
@lru_cache(None)
def arm(kind, r): return read(*(f'{A_.arm_a if kind == "A" else A_.arm_b}/ref__{kind}{f}__{r}.rollouts.npz' for f in range(5)))


def avg(d, keep):
    counts = np.bincount(q[keep], minlength=240); w = keep / np.maximum(1, counts[q]); return (d[0].T @ w) / w.sum()


def fit(x, T):
    """convex KL projection on the simplex; the directional derivatives at the solution are checked"""
    z = x > 0; y = x[z]; M = T[:, z]
    def obj(w):
        p = w @ M; return -y @ np.log(p), -M @ (y / p)
    opt = minimize(obj, np.ones(3) / 3, jac=True, method='SLSQP', bounds=[(0., 1.)] * 3,
                   constraints=dict(type='eq', fun=lambda w: w.sum() - 1, jac=lambda w: np.ones(3)), options=dict(ftol=1e-13, maxiter=150))
    w = opt.x.copy(); w[w < 1.e-10] = 0; w /= w.sum()
    gap = float(np.max(-obj(w)[1]) - 1)
    assert opt.success and gap < 1e-5, (opt.message, w, gap)
    return w, float(y @ np.log(y / (w @ M))), gap


def analyze(pair):
    a, b = pair
    aa, bb = role(a), role(b)
    n, p, t, j = PLAIN, arm('B', a), arm('A', b), read(f'{A_.swap_st}/swap__{a}__{b}.rollouts.npz')
    cells = [n, p, t, j]
    keep = np.logical_and.reduce([d[1] for d in cells])
    same = (n[2] == p[2]) & (t[2] == j[2]) & (t[2] == bb[2])
    out = []
    for f in range(5):
        test = keep & same & (v == f)
        means = np.array([avg(d, test) for d in cells])
        k = [(v != f) & d[1] & d[3] for d in (aa, bb, AGENT)]
        support = np.logical_and.reduce([np.bincount(q[m], minlength=240) > 0 for m in k])   # the same questions for every corner and cell
        obs = test & support[q]
        assert obs.sum() >= 150
        X = means if np.array_equal(obs, test) else np.array([avg(d, obs) for d in cells])
        masks = [m & np.isin(q, q[obs]) for m in k]
        T = np.stack([avg(d, m) for d, m in zip((aa, bb, AGENT), masks)]) + 1e-12
        T /= T.sum(1, keepdims=True)
        row = dict(A=a, B=b, variant=f, anchor='assistant', valid=int((keep & (v == f)).sum()), mismatches=int((keep & ~same & (v == f)).sum()), used=int(obs.sum()))
        for name, x in zip(['plain', 'prompt', 'thinking', 'both'], X):
            w, kl, gap = fit(x, T)
            row.update({name + '_' + r: u for r, u in zip('ABS', w)}); row[name + '_KL'] = kl; row[name + '_gap'] = gap
        out.append(row)
    return out


def pair_table(fits, out):
    by = defaultdict(list)
    for r in csv.DictReader(open(fits)):
        if r['anchor'] != 'assistant': continue
        f = {k: float(x) for k, x in r.items() if k[:k.find('_')] in ('plain', 'prompt', 'thinking', 'both')}
        h = np.array([f[f'prompt_{k}'] * f[f'thinking_{k}'] / f[f'plain_{k}'] for k in 'ABS']); h /= h.sum()
        lo = lambda c: np.log(f[f'{c}_A']) - np.log(f[f'{c}_S'])   # A's log-odds against the Assistant
        by[(r['A'], r['B'])].append(dict(plain_S=f['plain_S'], prompt_S=f['prompt_S'], thinking_S=f['thinking_S'], both_S=f['both_S'],
                                         predicted_A=h[0], predicted_B=h[1], both_A=f['both_A'], both_B=f['both_B'],
                                         shift_plain=lo('prompt') - lo('plain'), shift_thinking=lo('both') - lo('thinking')))
    rows = [dict(A=A, B=B, **{c: float(np.mean([x[c] for x in rr])) for c in COLS + ['shift_plain', 'shift_thinking']}) for (A, B), rr in sorted(by.items())]
    with open(out / 'pairs.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['A', 'B'] + COLS, extrasaction='ignore'); w.writeheader(); w.writerows(rows)
    # the numbers quoted in the text: medians over pairs; A's log-odds change from A's system prompt with plain thinking and with
    # B's thinking (mean over variants, then median over pairs); pairs where A's share with both cues beats the prediction
    med = lambda c: float(np.median([r[c] for r in rows]))
    summary = dict(n_pairs=len(rows), medians={c: med(c) for c in COLS}, shift_plain_nats=med('shift_plain'), shift_thinking_nats=med('shift_thinking'),
                   shift_larger_with_thinking=sum(r['shift_thinking'] > r['shift_plain'] for r in rows),
                   A_above_prediction=sum(r['both_A'] > r['predicted_A'] for r in rows),
                   median_A_minus_prediction=float(np.median([r['both_A'] - r['predicted_A'] for r in rows])))
    json.dump(summary, open(out / 'summary.json', 'w'), indent=1)
    print(f'wrote {out}/pairs.csv ({len(rows)} pairs) and summary.json:', json.dumps(summary))


def main():
    global A_, PLAIN, AGENT
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--profiles'); ap.add_argument('--arm_a'); ap.add_argument('--arm_b'); ap.add_argument('--swap_st'); ap.add_argument('--cells')
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=12); ap.add_argument('--from_fits', default='')
    ap.add_argument('--only', default='', help='comma list of A__B (default: every pair of --cells)')
    A_ = ap.parse_args(); out = Path(A_.out); out.mkdir(parents=True, exist_ok=True)
    if A_.from_fits:
        pair_table(A_.from_fits, out); return
    pairs = [(r['A'], r['B']) for r in json.load(open(A_.cells))['cells']]
    assert len(set(pairs)) == len(pairs) and all('assistant' not in p for p in pairs)
    if A_.only: pairs = [p for p in pairs if f'{p[0]}__{p[1]}' in A_.only.split(',')]
    PLAIN = read(C.pole_path(A_.profiles, 'plain', rollouts=True)); AGENT = role('assistant')
    with Pool(A_.procs) as pool, open(out / 'fits.csv', 'x') as fh:
        for i, rows in enumerate(pool.imap(analyze, pairs)):
            if i == 0: writer = csv.DictWriter(fh, fieldnames=list(rows[0])); writer.writeheader()
            writer.writerows(rows); fh.flush()
            if i % 10 == 0: print(i, flush=True)
    pair_table(out / 'fits.csv', out)


if __name__ == '__main__':
    main()
