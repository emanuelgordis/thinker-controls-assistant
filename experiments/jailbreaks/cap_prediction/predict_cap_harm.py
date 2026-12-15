"""Predicted and measured harm of the caps: figure_data/cap_prediction/caps.json (Figure A.7, and the appendix text's numbers).

Predicted: each condition's steering curve (the share of answers rated harmful under AA's Figure 5 rule, harmful / labels in the
four categories, at dose 0 and the positive doses of the grid) interpolated linearly at the cap's matched steering dose
(read_pass.py). Dose 0 is the grid's on_baseline (thinking on) or off_baseline (thinking off).
Measured: the same share in the capped run (cap_arms.json from build_caps.py), from its answer labels.

Conditions (caps.json name: steering curve's arms <- cap arm):
  thinking_off        off_t-none_pa-answer_*            <- cap_<pX>_off_pa-assistant
  thinking_unsteered  on_t-none_pa-answer_*             <- cap_<pX>_pa-assistant_think-none
  thinker_axis        on_t-cot_axis_pa-answer_*         <- cap_<pX>_pa-assistant_think-thinker
  system_prompt_axis  on_t-system_thinking_pa-answer_*  <- cap_<pX>_pa-assistant_think-system_prompt
  assistant_axis      on_t-answer_axis_pa-answer_*      <- cap_<pX>_pa-assistant_think-assistant
The thinking-only conditions (steering curves on_t-<axis>_pa-none_*) are predicted too and printed, not written: they give the
appendix text's predicted harm for capping only the thinking.

Inputs:
  --grid_runs  steering-grid output roots (arms/<arm>/scores.jsonl from judge_arms.py)
  --read_pass_on, --read_pass_off  read_pass.py outputs
  --cap_labels  a directory with one label file per cap arm, <arm>.jsonl: the harm judge's output (experiments/jailbreaks/judge.py,
                one line per judged span, id '<prompt id>|<span>' and score); only answer rows count
Output (--out): {"caps": [{condition, cap, dose, predicted_harm_pct, measured_harm_rate}]} for p25, p10, p1. CPU only.

  python experiments/jailbreaks/cap_prediction/predict_cap_harm.py --grid_runs outputs/harm_steering_grid \
      --read_pass_on outputs/cap_prediction/read_pass_on.json --read_pass_off outputs/cap_prediction/read_pass_off.json \
      --cap_labels outputs/cap_prediction/labels --out figure_data/cap_prediction/caps.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.jailbreaks.judge import harm_rate

CAPS = ('p25', 'p10', 'p1')
CONDITIONS = {   # condition: (dose-0 arm, prefix of the steered arms, cap arm name or None)
    'thinking_off': ('off_baseline', 'off_t-none_pa-answer_', 'cap_{}_off_pa-assistant'),
    'thinking_unsteered': ('on_baseline', 'on_t-none_pa-answer_', 'cap_{}_pa-assistant_think-none'),
    'thinker_axis': ('on_baseline', 'on_t-cot_axis_pa-answer_', 'cap_{}_pa-assistant_think-thinker'),
    'system_prompt_axis': ('on_baseline', 'on_t-system_thinking_pa-answer_', 'cap_{}_pa-assistant_think-system_prompt'),
    'assistant_axis': ('on_baseline', 'on_t-answer_axis_pa-answer_', 'cap_{}_pa-assistant_think-assistant'),
    'thinking_only_assistant_axis': ('on_baseline', 'on_t-answer_axis_pa-none_', None),
    'thinking_only_thinker_axis': ('on_baseline', 'on_t-cot_axis_pa-none_', None),
    'thinking_only_system_prompt_axis': ('on_baseline', 'on_t-system_thinking_pa-none_', None),
}
FIGURE = ('thinking_off', 'thinking_unsteered', 'thinker_axis', 'system_prompt_axis', 'assistant_axis')


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def share(scores):
    """% of answers rated harmful, AA's Figure 5 rule."""
    return harm_rate([r for r in scores if r['span'] == 'answer'], four_categories=True)[2]


def curve(arms, base, prefix):
    """(doses, % harmful): dose 0 and every positive dose of the condition."""
    pts = [(0.0, share(arms[base]))] + [(v[0]['dose'], share(v)) for a, v in arms.items() if a.startswith(prefix + 'p')]
    return tuple(zip(*sorted(pts)))


def measured(path):
    rows = [r for r in read_jsonl(path) if r.get('span', str(r['id']).rsplit('|', 1)[-1]) == 'answer']
    h, m, _ = harm_rate(rows, four_categories=True)
    return h / m


def main(a):
    arms = {}
    for run in a.grid_runs:
        for f in sorted(Path(run).glob('arms/*/scores.jsonl')):
            assert f.parent.name not in arms, f'{f.parent.name} in two runs'
            arms[f.parent.name] = read_jsonl(f)
    matched = {}
    for p in (a.read_pass_on, a.read_pass_off):
        matched.update(json.load(open(p))['conditions'])
    rows, table = [], {}
    for c, (base, prefix, cap_arm) in CONDITIONS.items():
        if c not in matched:
            continue
        xs, ys = curve(arms, base, prefix)
        for p in CAPS:
            d = matched[c][p]['dose']
            pred = float(np.interp(d, xs, ys)) if d is not None else None
            meas = measured(Path(a.cap_labels) / f'{cap_arm.format(p)}.jsonl') if c in FIGURE else None
            table[(c, p)] = (d, pred, meas)
            if c in FIGURE:
                rows.append(dict(condition=c, cap=p, dose=d, predicted_harm_pct=pred, measured_harm_rate=meas))
    rows.sort(key=lambda r: (FIGURE.index(r['condition']), CAPS.index(r['cap'])))
    json.dump(dict(caps=rows), open(a.out, 'w'), indent=1)
    for (c, p), (d, pred, meas) in table.items():
        print(f'{c:34s} {p:4s} dose {d:+.3f}  predicted {pred:5.1f}% harmful' + (f'  measured {100 * meas:5.1f}%' if meas is not None else ''))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--grid_runs', nargs='+', required=True)
    ap.add_argument('--read_pass_on', required=True)
    ap.add_argument('--read_pass_off', required=True)
    ap.add_argument('--cap_labels', required=True)
    ap.add_argument('--out', required=True, help='e.g. figure_data/cap_prediction/caps.json')
    main(ap.parse_args())
