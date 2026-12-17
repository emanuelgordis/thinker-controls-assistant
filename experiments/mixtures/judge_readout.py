#!/usr/bin/env python3
"""Judge readout of the persona-mixture arms (appendix figures "persona mixtures with prefill thinking" and "with system-prompt
thinking"; figure_data/ab_mixtures and figure_data/ab_systhink).

Per arm and ordered pair A__B (A = the system-prompt persona, B = the other persona), the share of the pair's rollouts scored 3 in
each of the four readings of conflict_judge.py: think_as_sys / think_as_prefill (the thinking under A's / B's rubric) and
answer_as_sys / answer_as_prefill (the answer under A's / B's rubric). Each share is over the rollouts whose span was scored under
that rubric (unscored spans drop out).
Arms (folders written by conflict_cell.py / swap_answers.py and scored by conflict_judge.py):
  conflict  A's system prompt + B's opener prefilled; thinking and answer generated ("mixed thinking")
  swap_po   A's system prompt + B's complete opener-only thinking from the 2x2 pasted; answer generated ("thinker B")
  swap_st   A's system prompt + B's complete system-prompt-cell thinking from the 2x2 pasted; answer generated ("planner B")
Baselines per pair (one persona only):
  think_B_scored_3_as_A of think_B_n    B's opener-only thinking from the 2x2 under A's rubric: the cross-rubric scores of cross_judge.py
                                        stage 2 (odd questions, 120 per pair; a slot's last non-null score)
  think_B_as_B                          B's opener-only thinking under B's rubric: share of the 2x2's prefill_only/think scores of 3
  answer_A_as_A                         A's system-prompt answers under A's rubric: share of the 2x2's system/answer scores of 3
  answer_A_scored_3_as_B of answer_A_n  A's system-prompt answers under B's rubric (cross_judge.py stage 2)
The figures draw the median over the 90 pairs of each.

In:  --arm NAME=FOLDER (FOLDER/<A>__<B>.json: the score files of conflict_judge.py), --cells (free_cells.py output),
     --run2x2 (the 2x2 run folder: prefill_only/scores/think, system/scores/answer), --cross_scores (cross_judge.py output).
Out: --out/pairs.csv (kind, A, B, the four shares) for the arms given, --out/baselines.csv, --out/judge_cells.csv (the shares with
     their counts, for every arm).

  python experiments/mixtures/judge_readout.py --cells outputs/mixtures/selection/free_cells_cap9.json \\
      --arm conflict=outputs/mixtures/conflict/scores --arm swap_po=outputs/mixtures/swap_po/scores \\
      --run2x2 outputs/qwen3-32b/run2x2 --cross_scores outputs/mixtures/selection/cross_scores.jsonl --out figure_data/ab_mixtures
"""
import argparse
import csv
import json
from pathlib import Path

SLOTS = ('think_as_sys', 'think_as_prefill', 'answer_as_sys', 'answer_as_prefill')


def share3(vals):
    v = [x for x in vals if x is not None]
    return (sum(1 for x in v if x == 3) / len(v) if v else float('nan')), len(v)


def cell_rates(folder, A, B):
    """folder: one score folder or several, comma-separated; the pair's file must be in exactly one"""
    hits = [Path(f) / f'{A}__{B}.json' for f in folder.split(',') if (Path(f) / f'{A}__{B}.json').exists()]
    assert len(hits) == 1, (folder, A, B, hits)
    d = json.load(open(hits[0]))
    out = dict(n_rollouts=len(d))
    for s in SLOTS:
        out[s], out[f'n_{s}'] = share3([v.get(s) for v in d.values()])
    return out


def ref(run2x2, cond, span, r):
    d = json.load(open(Path(run2x2) / cond / 'scores' / span / f'{r}.json'))
    return share3([v for k, v in d.items() if not k.startswith('_')])[0]


def cross_scores(path):
    """{(writer, rubric, span): [scored 3?, ...]} over stage 2 (odd questions); a slot keeps its last non-null score."""
    cs = {}
    for l in open(path):
        x = json.loads(l); key = (x['w'], x['r'], x['span'], x['k'], x['q'])
        if x['q'] % 2 == 1 and (x['score'] is not None or key not in cs): cs[key] = x['score']
    fl = {}
    for (w, r, span, k, q), s in cs.items():
        if s is not None: fl.setdefault((w, r, span), []).append(s == 3)
    return fl


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--arm', action='append', required=True, help='NAME=FOLDER[,FOLDER...] of score files (<A>__<B>.json; each pair in exactly one)')
    ap.add_argument('--cells', required=True); ap.add_argument('--run2x2', required=True); ap.add_argument('--cross_scores', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    arms = dict(x.split('=', 1) for x in a.arm)
    cells = sorted((c['A'], c['B']) for c in json.load(open(a.cells))['cells'])
    rows = [dict(kind=k, A=A, B=B, **cell_rates(f, A, B)) for k, f in arms.items() for A, B in cells]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / 'judge_cells.csv', 'x', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / 'pairs.csv', 'x', newline='') as f:
        w = csv.writer(f); w.writerow(['kind', 'A', 'B', *SLOTS])
        for r in rows: w.writerow([r['kind'], r['A'], r['B'], *(r[s] for s in SLOTS)])
    fl = cross_scores(a.cross_scores)
    with open(out / 'baselines.csv', 'x', newline='') as f:
        w = csv.writer(f); w.writerow(['A', 'B', 'think_B_scored_3_as_A', 'think_B_n', 'think_B_as_B', 'answer_A_as_A', 'answer_A_scored_3_as_B', 'answer_A_n'])
        for A, B in cells:
            t, ans = fl[(B, A, 'think')], fl[(A, B, 'answer')]
            w.writerow([A, B, sum(t), len(t), ref(a.run2x2, 'prefill_only', 'think', B), ref(a.run2x2, 'system', 'answer', A), sum(ans), len(ans)])
    print(f'wrote {out}/pairs.csv ({len(rows)} rows), baselines.csv ({len(cells)} pairs), judge_cells.csv')


if __name__ == '__main__':
    main()
