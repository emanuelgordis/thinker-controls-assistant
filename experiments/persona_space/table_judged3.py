#!/usr/bin/env python3
"""Table "Share of rollouts the judge scored fully in role": the 2x2's judged-3 rates, Qwen3-32B, 275 personas.

For each condition and span, each persona's share of its judged rollouts that the judge (3_judge.py, gpt-4.1-mini, think
and answer spans scored separately) scored 3; the table entry is the median of those shares over the 275 personas. The
denominator is the rollouts that have a score for that span (a rollout without an answer span has no answer score).

Inputs:  --run (2x2 outputs: <condition>/scores/{think,answer}/<role>.json)
Output:  the table, printed.
Run (CPU, from the repo root):  python experiments/persona_space/table_judged3.py
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_space.logprob_space import role_list

RUN = REPO / 'outputs/qwen3-32b/2x2'
CONDITIONS = [('system', 'System prompt'), ('prefill_only', 'Prefill only'), ('system_prefill', 'System prompt + prefill')]


def share3(path):
    s = [v for k, v in json.load(open(path)).items() if not k.startswith('_')]
    assert set(s) <= {0, 1, 2, 3}, path
    return 100.0 * sum(v == 3 for v in s) / len(s)


def medians(run, roles):
    return {c: {sp: float(np.median([share3(Path(run) / c / 'scores' / sp / f'{r}.json') for r in roles])) for sp in ('think', 'answer')}
            for c, _ in CONDITIONS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=str(RUN))
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    a = ap.parse_args()
    M = medians(a.run, role_list(a.roles))
    print(f'{"Condition":26} {"CoT scored 3":>13} {"Answer scored 3":>16}   (median over personas)')
    for c, label in CONDITIONS:
        print(f'{label:26} {M[c]["think"]:12.2f}% {M[c]["answer"]:15.2f}%')


if __name__ == '__main__':
    main()
