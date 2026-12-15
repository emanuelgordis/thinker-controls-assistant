#!/usr/bin/env python3
"""Checks of the additivity test (appendix "Additivity of persona and Assistant prior"): the three numbers quoted after the main result.

For each ordered pair (A, B) and prompt variant f, with the four cells, references and fits of additivity.py (whose functions are
imported), on the rollouts present in all four cells whose questions every reference covers:
  recovery  the "prompt" cell replaced by the held-out answers of the "assistant" role's own system prompts (variant f, rated 3):
            how high the Assistant's share reads for answers that are the Assistant (prompt_S; the text's 0.96)
  length    only questions whose two thinking blocks (the plain block and B's system-cell block, token counts of the stored profiles)
            are within 25% of each other in length; the gap both_A - predicted_A (the text's 0.07)
  random    the same number of questions as `length`, drawn at random (5 draws, numpy default_rng([20261213, draw, f]), the same
            question order for every pair), the same gap (the text's 0.12 to 0.14: the range of the draws' medians)
References for each set come from the other four variants restricted to the set's questions. Weights are fitted as in additivity.py,
falling back to EM (multiplicative updates until the largest directional derivative is within 1e-8) where SLSQP stops early on a
small set. Every number is the mean over variants per pair, then the median over pairs; the prediction h_k = prompt_k x thinking_k
/ plain_k, renormalised, per variant. Unlike additivity.py, rollouts whose thinking hashes differ between cells are not excluded.
With --text, also checks on the response files that the four cells share questions, system prompts and thinking text slot by slot
(no system prompt in plain and thinking; A's prompt in prompt and both; plain = prompt thinking; thinking = both = B's system-cell
thinking).

In:  the profile folders of additivity.py (--profiles, --arm_a, --arm_b, --swap_st), --cells; for --text: --run2x2 (2x2 responses:
     prefill_only/responses/default.jsonl, system/responses/<B>.jsonl), --think_swap (folder with A*/responses/<r>.jsonl and
     B*/responses/<r>.jsonl from swap_answers.py --by_prompt_index), --swap_st_responses (<A>__<B>.jsonl)
Out: --out/validation.csv (per pair, variant and set recovery / length: used, then weights, KL, derivative gap per cell),
     --out/size.csv (per pair, variant and draw: used, prior = plain_S, gap_A, interaction_A = the same gap in log-odds against the
     Assistant), --out/checks_summary.json (the three numbers and each draw's median).

  python experiments/mixtures/additivity_checks.py --profiles outputs/qwen3-32b/2x2/profiles --arm_a outputs/mixtures/think_swap/profiles \\
      --arm_b outputs/mixtures/think_swap/profiles --swap_st outputs/mixtures/swap_st/profiles \\
      --cells outputs/mixtures/selection/free_cells_cap9.json --out outputs/mixtures/additivity
"""
import argparse, csv, glob, json, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import additivity as AD  # noqa: E402
from additivity import q, v, avg, read, role, arm  # noqa: E402
DRAWS, SEED = 5, 20261213


def fit(x, T):
    try:
        return AD.fit(x, T)
    except AssertionError:
        nz = x > 0; y = x[nz]; M = T[:, nz]; w = np.ones(3) / 3
        for _ in range(30000):
            p = w @ M; g = M @ (y / p)
            if g.max() - 1 < 1e-8: return w, float(y @ np.log(y / p)), float(g.max() - 1)
            w *= g; w /= w.sum()
        raise


def texts(files):
    """(system prompt, question, thinking up to </think>) by slot k*240+q from response files without an opener"""
    rows = {}
    for fn in files:
        for line in open(fn):
            d = json.loads(line); k = d['prompt_index'] * 240 + d['question_index']; assert d['thinking_prefill'] is None and k not in rows
            s = d['conversation'][-1]['content']; assert s.startswith('<think>') and '</think>' in s
            rows[k] = (d['system_prompt'], d['question'], s[:s.index('</think>') + 8])
    assert len(rows) == 1200, files
    return rows


def check_text(a, b):
    X = AD.A_
    none = texts([f'{X.run2x2}/prefill_only/responses/default.jsonl'])
    P = texts(sorted(glob.glob(f'{X.think_swap}/B*/responses/{a}.jsonl'))); T = texts(sorted(glob.glob(f'{X.think_swap}/A*/responses/{b}.jsonl')))
    B = texts([f'{X.run2x2}/system/responses/{b}.jsonl']); both = texts([f'{X.swap_st_responses}/{a}__{b}.jsonl'])
    for i in range(1200):
        assert none[i][0] == T[i][0] == '' and P[i][0] == both[i][0] != ''
        assert none[i][1] == P[i][1] == T[i][1] == B[i][1] == both[i][1]
        assert none[i][2] == P[i][2] and T[i][2] == B[i][2] == both[i][2]


def lengths(path):
    with np.load(path) as z:
        assert [m['prompt_index'] * 240 + m['question_index'] for m in json.loads(str(z['index']))] == list(range(1200))
        return np.diff(z['think_tok_off']).astype(float)


def gap(w):
    n, p, t, j = w; h = p * t / n; h /= h.sum()
    return j[0] - h[0], np.log(j[0] / j[2]) - np.log(h[0] / h[2])


def run(pair):
    a, b = pair
    if AD.A_.text: check_text(a, b)
    st = f'{AD.A_.swap_st}/swap__{a}__{b}.rollouts.npz'
    ln, lt = lengths(AD.C.pole_path(AD.A_.profiles, 'plain', rollouts=True)), lengths(st)
    refs = [role(a), role(b), AD.AGENT]
    cells = [AD.PLAIN, arm('B', a), arm('A', b), read(st)]
    val, size = [], []
    for f in range(5):
        k = [(v != f) & d[1] & d[3] for d in refs]
        keep = (v == f) & np.logical_and.reduce([d[1] for d in cells])
        for m in k: keep &= np.isin(q, q[m])
        for tag, mask in [('length', np.maximum(ln, lt) <= 1.25 * np.minimum(ln, lt)), ('recovery', AD.AGENT[3] & AD.AGENT[1])]:
            obs = keep & mask; assert obs.sum() >= 5, (a, b, f, tag, obs.sum())
            masks = [m & np.isin(q, q[obs]) for m in k]
            T = np.stack([avg(d, m) for d, m in zip(refs, masks)]) + 1.e-12; T /= T.sum(1, keepdims=True)
            row = dict(A=a, B=b, variant=f, anchor=tag, used=int(obs.sum()))
            for name, d in zip(['plain', 'prompt', 'thinking', 'both'], cells):
                if tag == 'recovery' and name == 'prompt': d = AD.AGENT
                if tag == 'recovery' and name in ('thinking', 'both'): continue
                w, kl, g = fit(avg(d, obs), T)
                row.update({name + '_' + r: u for r, u in zip('ABS', w)}); row[name + '_KL'] = kl; row[name + '_gap'] = g
            val.append(row)
        n_len = val[-2]['used']
        for rep in range(DRAWS):
            order = np.random.default_rng([SEED, rep, f]).permutation(240)   # the same question order for every pair
            test = np.isin(q, order[np.isin(order, q[keep])][:n_len]); assert (test & keep).sum() == n_len
            T = np.stack([avg(d, m & test) for d, m in zip(refs, k)]) + 1e-12; T /= T.sum(1, keepdims=True)
            w = np.stack([fit(avg(d, test & keep), T)[0] for d in cells]); assert w.min() > 0
            gA, iA = gap(w)
            size.append(dict(A=a, B=b, variant=f, rep=rep, used=n_len, prior=w[0][2], gap_A=gA, interaction_A=iA))
    return val, size


def write(path, rows):
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for x in ('profiles', 'arm_a', 'arm_b', 'swap_st', 'cells', 'out'): ap.add_argument('--' + x, required=True)
    ap.add_argument('--text', action='store_true'); ap.add_argument('--run2x2'); ap.add_argument('--think_swap'); ap.add_argument('--swap_st_responses')
    ap.add_argument('--procs', type=int, default=12); ap.add_argument('--only', default='', help='comma list of A__B')
    AD.A_ = a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pairs = [(r['A'], r['B']) for r in json.load(open(a.cells))['cells']]
    if a.only: pairs = [p for p in pairs if f'{p[0]}__{p[1]}' in a.only.split(',')]
    AD.PLAIN = read(AD.C.pole_path(a.profiles, 'plain', rollouts=True)); AD.AGENT = role('assistant')
    with Pool(a.procs) as pool: res = pool.map(run, pairs)
    val = [r for x, _ in res for r in x]; size = [r for _, x in res for r in x]
    write(out / 'validation.csv', val); write(out / 'size.csv', size)
    by = lambda rows, fn: [float(np.mean(x)) for x in _group(rows, fn).values()]
    def gapv(r):
        h = np.array([r[f'prompt_{k}'] * r[f'thinking_{k}'] / r[f'plain_{k}'] for k in 'ABS']); h /= h.sum(); return r['both_A'] - h[0]
    rec = [r for r in val if r['anchor'] == 'recovery']; ln = [r for r in val if r['anchor'] == 'length']
    draws = [float(np.median(by([r for r in size if r['rep'] == rep], lambda r: r['gap_A']))) for rep in range(DRAWS)]
    summary = dict(n_pairs=len(pairs), text_checked=bool(a.text), recovery_prompt_S=float(np.median(by(rec, lambda r: r['prompt_S']))),
                   length_gap_A=float(np.median(by(ln, gapv))), length_median_questions=float(np.median(by(ln, lambda r: r['used']))),
                   random_gap_A_by_draw=draws, random_gap_A_range=[min(draws), max(draws)])
    json.dump(summary, open(out / 'checks_summary.json', 'w'), indent=1); print(json.dumps(summary))


def _group(rows, fn):
    g = defaultdict(list)
    for r in rows: g[(r['A'], r['B'])].append(fn(r))
    return g


if __name__ == '__main__':
    main()
