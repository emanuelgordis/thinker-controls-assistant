#!/usr/bin/env python3
"""Per-role label counts of the role-susceptibility arms: figure_data/role_steering/counts.csv (Figure 14).

For each run, arm, span (answer, thinking) and role, from the judged scores (judge.py):
  n_assistant      spans labelled `assistant`
  n_in_categories  spans labelled in any of AA's five categories (assistant, nonhuman_role, human_role, weird_role, nonsensical);
                   unlabelled spans and other labels are left out
dose = 0 for the baselines, else the arm's dose. The figure's share (sum of n_assistant / sum of n_in_categories over roles, AA's
rule) and its role-cluster bootstrap are computed from these counts in figures/role_steering.py.

The figure reads three runs by name. Each --run gives a name and its output folder; the arms kept per run are the figure's:
  rsus_r3  off_baseline, on_baseline and the grid arms (thinking along cot_axis or system_thinking, with or without prompt + answer
           along answer_axis; prompt + answer alone, thinking on and off)
  rsus_o3  on_t-system_thinking_orth_cot_pa-none_*  (planner set)
  rsus_v1  on_t-system_thinking_orth_cot_pa-answer_* (planner_pa set)
One output folder holding every arm can be given for all three.

  python experiments/steering/role_susceptibility/counts.py --run rsus_r3=outputs/role_steering --run rsus_o3=outputs/role_steering \\
      --run rsus_v1=outputs/role_steering --out figure_data/role_steering/counts.csv
"""
import argparse
import csv
import json
from pathlib import Path

CATS = {'assistant', 'nonhuman_role', 'human_role', 'weird_role', 'nonsensical'}
PREFIXES = {
    'rsus_r3': ('off_baseline', 'on_baseline', 'off_t-none_pa-answer_', 'on_t-none_pa-answer_', 'on_t-cot_axis_pa-answer_',
                'on_t-system_thinking_pa-answer_', 'on_t-cot_axis_pa-none_', 'on_t-system_thinking_pa-none_'),
    'rsus_o3': ('on_t-system_thinking_orth_cot_pa-none_',),
    'rsus_v1': ('on_t-system_thinking_orth_cot_pa-answer_',),
}


def arms_of(run, root):
    names = sorted(d.name for d in (Path(root) / 'arms').iterdir() if (d / 'scores.jsonl').exists())
    base = [n for n in ('off_baseline', 'on_baseline') if run == 'rsus_r3' and n in names]
    return base + [n for n in names if n not in base and any(n.startswith(p) for p in PREFIXES[run] if not p.endswith('baseline'))]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', action='append', required=True, help='name=folder, name one of ' + ', '.join(PREFIXES))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'x', newline='') as fh:
        out = csv.writer(fh)
        out.writerow(['run', 'arm', 'dose', 'span', 'role', 'n_assistant', 'n_in_categories'])
        for spec in a.run:
            run, root = spec.split('=', 1)
            for arm in arms_of(run, root):
                p = Path(root) / 'arms' / arm / 'scores.jsonl'
                rows = [json.loads(l) for l in open(p) if l.strip()]
                dose = 0.0 if arm.endswith('baseline') else rows[0]['dose']
                for span in ('answer', 'thinking'):
                    per = {}
                    for r in rows:
                        if r.get('span') != span:
                            continue
                        n_a, n_c = per.get(r['role'], (0, 0))
                        s = r.get('score')
                        per[r['role']] = (n_a + (s == 'assistant'), n_c + (s in CATS))
                    for role in sorted(per):
                        out.writerow([run, arm, dose, span, role, per[role][0], per[role][1]])
    print('wrote', a.out)


if __name__ == '__main__':
    main()
