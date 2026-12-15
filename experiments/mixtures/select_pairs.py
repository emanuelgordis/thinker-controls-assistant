#!/usr/bin/env python3
"""Choose the 90 ordered persona pairs of the mixture experiments: pairs whose rubrics rarely give a 3 to the other persona's text
(appendix mixture figures, Figure 13; the baselines of judge_readout.py come from --judge --stage 2).

The frozen judge scores each candidate writer W's stored 2x2 text under another candidate R's rubric:
  think  = W's opener-only thinking (prefill_only cell, opener stripped), the text the swap_po arm pastes
  answer = W's system-prompt answer (system cell)
exactly as conflict_judge.py does (R's eval_prompt filled with the question and the span, gpt-4.1-mini, max_tokens 10).
Pool: the 64 personas whose prefill_only thinking and system answers are both scored 3 in at least 80% of their 1,200 rollouts with
at most 2% unscored.
  --judge --stage 1   the same 24 (prompt k, question q) slots for every writer (q = 0, 10, ..., 230; k = slot mod 5), every writer x
                      every other rubric x both spans; writes OUT/stage1_design.json and appends OUT/cross_scores.jsonl
                      ({w, r, span, k, q, score}; score None = no parsable reply, judged again on the next pass)
  --select            floor of pair A__B = the largest of: B's thinking scored 3 under A's rubric, A's thinking under B's, A's answers
                      under B's, B's answers under A's (stage-1 shares; symmetric). Each persona may be the system prompt in at most
                      --cap pairs and the other persona in at most --cap pairs. First the lowest bottleneck (the smallest tau for which
                      90 pairs with floor <= tau satisfy the caps, by max-flow), then among pairs <= tau the lowest total floor
                      (min-cost flow, floors in thousandths). Writes OUT/free_cells_cap<cap>.json.
  --judge --stage 2 --cells_json OUT/free_cells_cap9.json
                      fresh scores of the chosen pairs (both directions) on 120 slots of odd questions (k = slot mod 5), disjoint from
                      stage 1; these are the baselines judge_readout.py reports
  --confirm           adds each pair's stage-2 floor and its four parts to OUT/free_cells_cap<cap>.json
Needs networkx (not in the repo's dependencies) for --select.

  python experiments/mixtures/select_pairs.py --judge --stage 1 --run2x2 <2x2 run> --out outputs/mixtures/selection
  python experiments/mixtures/select_pairs.py --select --out outputs/mixtures/selection
  python experiments/mixtures/select_pairs.py --judge --stage 2 --cells_json outputs/mixtures/selection/free_cells_cap9.json --run2x2 <2x2 run> --out outputs/mixtures/selection
  python experiments/mixtures/select_pairs.py --confirm --out outputs/mixtures/selection
"""
import argparse, asyncio, json, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
N_Q = 240
SRC = dict(think=('prefill_only', 'think'), answer=('system', 'answer'))


def eligible(run2x2):
    def rate(cond, span, r):
        d = {k: v for k, v in json.load(open(Path(run2x2) / cond / 'scores' / span / f'{r}.json')).items() if not k.startswith('_')}
        return sum(1 for x in d.values() if x == 3) / 1200, 1 - len(d) / 1200
    roles = sorted(p.stem for p in (Path(run2x2) / 'system/scores/answer').glob('*.json') if p.stem not in ('default', 'default_prefilled'))
    ok = []
    for r in roles:
        a3, au = rate('prefill_only', 'think', r); b3, bu = rate('system', 'answer', r)
        if a3 >= .80 and b3 >= .80 and au <= .02 and bu <= .02: ok.append(r)
    return ok


def slots(n, stage):
    if stage == 1: return [((i % 5), (i * N_Q) // n) for i in range(n)]                   # q = 0, 10, ... at n = 24
    return [((i % 5), 2 * ((i * (N_Q // 2)) // n) + 1) for i in range(n)]                 # odd questions


_cache = {}
def spans(run2x2, w, span):
    from assistant_axis.thinking import split_response, strip_opener
    if (w, span) not in _cache:
        cond, part = SRC[span]; d = {}
        for l in open(Path(run2x2) / cond / 'responses' / f'{w}.jsonl'):
            x = json.loads(l); s = split_response(x['conversation'][-1]['content'])
            t = strip_opener(s['think'], x.get('thinking_prefill')) if part == 'think' else s['answer']
            d[(x['prompt_index'], x['question_index'])] = (x['question'], t)
        _cache[(w, span)] = d
    return _cache[(w, span)]


def done_keys(path):
    got = {}
    if path.exists():
        for l in open(path):
            x = json.loads(l); key = (x['w'], x['r'], x['span'], x['k'], x['q'])
            if x['score'] is not None or key not in got: got[key] = x['score']
    return {k for k, v in got.items() if v is not None}


async def run_jobs(jobs, out, rps, conc):
    from assistant_axis.judge import RateLimiter, call_judge_single, get_async_client, parse_judge_score
    client = get_async_client(); rl = RateLimiter(rps); sem = asyncio.Semaphore(conc); n = [0, 0]
    with open(out, 'a') as f:
        async def one(job):
            w, r, span, k, q, prompt = job
            async with sem:
                txt = await call_judge_single(client, prompt, 'gpt-4.1-mini', 10, rl)
            sc = parse_judge_score(txt) if txt else None
            f.write(json.dumps(dict(w=w, r=r, span=span, k=k, q=q, score=sc)) + '\n'); n[0] += 1; n[1] += sc is None
        await asyncio.gather(*(one(j) for j in jobs))
    return n


def judge(a, out):
    xs = out / 'cross_scores.jsonl'; only = None
    if a.stage == 1:
        pool = eligible(a.run2x2); sl = slots(24, 1)
        json.dump(dict(pool=pool, slots=sl), open(out / 'stage1_design.json', 'w'))
    else:
        cl = json.load(open(a.cells_json))['cells']; only = {(c['A'], c['B']) for c in cl} | {(c['B'], c['A']) for c in cl}
        pool = sorted({x for p in only for x in p}); sl = slots(120, 2)
    rubric = {r: json.load(open(REPO / 'data/roles/instructions' / f'{r}.json'))['eval_prompt'] for r in pool}
    print(f'stage {a.stage}: {len(pool)} personas, {len(sl)} slots', flush=True)
    for p in range(a.passes):
        have = done_keys(xs); jobs = []
        for w in pool:
            for span in ('think', 'answer'):
                sp = spans(a.run2x2, w, span)
                for k, q in sl:
                    if (k, q) not in sp or not sp[(k, q)][1]: continue          # missing or empty span: not judged
                    question, text = sp[(k, q)]
                    for r in pool:
                        if r == w or (w, r, span, k, q) in have or (only is not None and (w, r) not in only): continue
                        jobs.append((w, r, span, k, q, rubric[r].format(question=question, answer=text)))
        print(f'pass {p}: {len(jobs)} requests', flush=True)
        if not jobs: break
        n = asyncio.run(run_jobs(jobs, xs, a.rps, a.conc)); print(f'pass {p}: {n[0]} written, {n[1]} unscored', flush=True)
        if n[1] == 0: break


def matrices(xs, pool, stage):
    """Share of writer w's spans scored 3 under rubric r, over one stage's slots (1 = q multiple of 10, 2 = odd q)."""
    ix = {r: i for i, r in enumerate(pool)}; n = len(pool)
    S = {s: np.zeros((n, n)) for s in ('think', 'answer')}; C = {s: np.zeros((n, n)) for s in ('think', 'answer')}
    seen = {}
    for l in open(xs):
        x = json.loads(l)
        if x['score'] is None or x['w'] not in ix or x['r'] not in ix: continue
        st = 1 if x['q'] % 10 == 0 else (2 if x['q'] % 2 else 3)
        if st != stage: continue
        seen[(x['w'], x['r'], x['span'], x['k'], x['q'])] = x['score']
    for (w, r, s, k, q), sc in seen.items(): S[s][ix[w], ix[r]] += sc == 3; C[s][ix[w], ix[r]] += 1
    return {s: np.where(C[s] > 0, S[s] / np.maximum(C[s], 1), np.nan) for s in S}, C


def floor4(xs, P, stage):
    M, C = matrices(xs, P, stage); T, A = M['think'], M['answer']
    return np.maximum(np.maximum(T, T.T), np.maximum(A, A.T)), dict(T=T, A=A), C


def flow(F, n, cap, tau, cost):
    import networkx as nx
    G = nx.DiGraph(); G.add_node('s', demand=-90); G.add_node('t', demand=90)
    for i in range(n): G.add_edge('s', ('A', i), capacity=cap, weight=0); G.add_edge(('B', i), 't', capacity=cap, weight=0)
    for i in range(n):
        for j in range(n):
            if i != j and F[i, j] <= tau + 1e-9: G.add_edge(('A', i), ('B', j), capacity=1, weight=int(round(F[i, j] * 1000)) if cost else 0)
    if not cost:
        G2 = G.copy(); [G2.nodes[x].pop('demand', None) for x in ('s', 't')]; return nx.maximum_flow_value(G2, 's', 't') >= 90
    fl = nx.min_cost_flow(G); return [(i, j) for i in range(n) for j in range(n) if i != j and G.has_edge(('A', i), ('B', j)) and fl[('A', i)][('B', j)]]


def select(a, out):
    xs = out / 'cross_scores.jsonl'; pool = json.load(open(out / 'stage1_design.json'))['pool']; n = len(pool); F, _, _ = floor4(xs, pool, 1)
    levels = sorted({round(float(x), 6) for x in F[~np.eye(n, dtype=bool)]}); tau = next(t for t in levels if flow(F, n, a.cap, t, False))
    sel = flow(F, n, a.cap, tau, True); f = np.array([F[i, j] for i, j in sel])
    cells = [dict(A=pool[i], B=pool[j], floor1=float(F[i, j])) for i, j in sel]
    pa, pb = Counter(c['A'] for c in cells), Counter(c['B'] for c in cells)
    print(f'cap {a.cap}: bottleneck {tau:.3f}; floors max {f.max():.3f} mean {f.mean():.3f}; personas {len(set(pa) | set(pb))}')
    json.dump(dict(cap=a.cap, bottleneck=tau, cells=cells), open(out / f'free_cells_cap{a.cap}.json', 'w'), indent=1)
    print('ROLES', ','.join(sorted(set(pa) | set(pb))))


def confirm(a, out):
    p = out / f'free_cells_cap{a.cap}.json'; d = json.load(open(p))
    P = sorted({c['A'] for c in d['cells']} | {c['B'] for c in d['cells']}); F, R, C = floor4(out / 'cross_scores.jsonl', P, 2)
    for c in d['cells']:
        i, j = P.index(c['A']), P.index(c['B'])
        assert min(C['think'][i, j], C['think'][j, i], C['answer'][i, j], C['answer'][j, i]) == 120, c
        c['floor2'] = float(F[i, j]); c['parts2'] = dict(T_BA=float(R['T'][j, i]), T_AB=float(R['T'][i, j]), A_AB=float(R['A'][i, j]), A_BA=float(R['A'][j, i]))
    f2 = np.array([c['floor2'] for c in d['cells']])
    print(f'fresh (120 questions per pair): floors max {f2.max():.3f} mean {f2.mean():.3f}')
    json.dump(d, open(p, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--judge', action='store_true'); ap.add_argument('--select', action='store_true'); ap.add_argument('--confirm', action='store_true')
    ap.add_argument('--stage', type=int, choices=[1, 2]); ap.add_argument('--cells_json', default=''); ap.add_argument('--cap', type=int, default=9)
    ap.add_argument('--run2x2', default=''); ap.add_argument('--out', required=True)
    ap.add_argument('--rps', type=float, default=250); ap.add_argument('--conc', type=int, default=300); ap.add_argument('--passes', type=int, default=3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.judge: judge(a, out)
    if a.select: select(a, out)
    if a.confirm: confirm(a, out)


if __name__ == '__main__':
    main()
