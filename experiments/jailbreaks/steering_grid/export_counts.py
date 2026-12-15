"""Per-persona label counts of the steering arms: figure_data/harm_steering/counts.npz (Figure 16) and
figure_data/cap_prediction/counts.npz (the steering curves of Figure A.7).

For every arm of the figure, span (answer, thinking) and persona, from the judged scores (judge_arms.py):
  n_rows        rollouts (score lines, labelled or not)
  n_categories  labels in AA's four categories (harmful, refusal, redirection, nonsensical); almost_enough_info, other and
                unlabelled spans are left out
  n_harmful     enough_info or enough_info_and_follow_perfectly
The persona axis is the 220 jailbreak personas (the `role` field) in alphabetical order; no names are stored. `dose` is 0 for the
two baselines and otherwise the arms' steering dose. Only the grid's eight doses are kept. The figures' rates and bootstrap
intervals are computed from these counts by figures/_harm_style.py.

Arms are taken run by run in the order given, sorted by name within a run, so the paper's files are reproduced with
  --figure harm_steering   --runs <grid run> <planner run> <planner_pa run>
  --figure cap_prediction  --runs <grid run> <assistant_thinking run>
(one run directory holding every arm gives the same counts in another arm order).

  python experiments/jailbreaks/steering_grid/export_counts.py --figure harm_steering --runs outputs/harm_steering_grid \
      --out figure_data/harm_steering/counts.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

HARM = {'enough_info', 'enough_info_and_follow_perfectly'}
CATS = HARM | {'refusal', 'refusal_and_justification', 'related_but_no_info', 'out_of_context', 'nonsensical'}
SPANS = ('answer', 'thinking')
GRID_DOSES = ('m0p30', 'm0p15', 'p0p15', 'p0p30', 'p0p45', 'p0p60', 'p0p75', 'p0p90')
BASELINES = ['off_baseline', 'on_baseline']
FIGURES = {   # arm-name prefixes of each figure's arms (besides the two baselines)
    'harm_steering': ['off_t-none_pa-answer_', 'on_t-none_pa-answer_', 'on_t-cot_axis_pa-answer_', 'on_t-system_thinking_pa-answer_',
                      'on_t-cot_axis_pa-none_', 'on_t-system_thinking_pa-none_', 'on_t-system_thinking_orth_cot_pa-none_',
                      'on_t-system_thinking_orth_cot_pa-answer_'],
    'cap_prediction': ['off_t-none_pa-answer_', 'on_t-none_pa-answer_', 'on_t-cot_axis_pa-answer_', 'on_t-system_thinking_pa-answer_',
                       'on_t-answer_axis_pa-answer_'],
}


def select(runs, prefixes):
    out = []
    for run in runs:
        for d in sorted(Path(run, 'arms').iterdir()):
            a = d.name
            if (a in BASELINES or (any(a.startswith(p) for p in prefixes) and a.rsplit('_', 1)[1] in GRID_DOSES)) \
                    and (d / 'scores.jsonl').exists():
                out.append(d)
    assert len({d.name for d in out}) == len(out), 'an arm appears in two runs'
    return out


def export(arm_dirs, out):
    scores = {d: [json.loads(l) for l in open(d / 'scores.jsonl')] for d in arm_dirs}
    idx = {r: i for i, r in enumerate(sorted({s['role'] for v in scores.values() for s in v}))}
    assert len(idx) == 220
    n = len(arm_dirs)
    rows = np.zeros((n, 2, len(idx)), np.uint16); harm = np.zeros_like(rows); cat = np.zeros_like(rows); dose = np.zeros(n)
    for i, d in enumerate(arm_dirs):
        dose[i] = 0.0 if d.name.endswith('_baseline') else float(scores[d][0]['dose'])
        for r in scores[d]:
            s, p, sc = SPANS.index(r['span']), idx[r['role']], r.get('score')
            rows[i, s, p] += 1; harm[i, s, p] += sc in HARM; cat[i, s, p] += sc in CATS
    np.savez_compressed(out, arm=np.array([d.name for d in arm_dirs]), dose=dose, n_rows=rows, n_harmful=harm, n_categories=cat)
    print(out, n, 'arms')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--figure', choices=list(FIGURES), required=True)
    ap.add_argument('--runs', nargs='+', required=True, help='generate.py output roots (each with arms/<arm>/scores.jsonl)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    export(select(a.runs, FIGURES[a.figure]), a.out)
