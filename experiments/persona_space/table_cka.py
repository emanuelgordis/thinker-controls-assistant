#!/usr/bin/env python3
"""Table "Centered kernel alignment between persona spaces": linear CKA between four persona banks, layer 32.

Banks (275 roles, equal weight, the default excluded): each role's mean layer-32 activation over its rollouts judged 3
on that span (float64, from the 2_activations.py archives and the 3_judge.py scores; the eligible rollouts are those
with both a score of 3 and an activation):
  T  = prefill_only / think   A  = system / answer   ST = system_prefill / think   SA = system_prefill / answer
Pairs: T-A (prefill CoT vs system-prompt assistant), ST-SA (system prompt + prefill: think vs answer), T-ST (thinking:
prefill vs system prompt + prefill), A-SA (assistant: system prompt vs system prompt + prefill).
Each bank is mean-centred; in the opener-removed setting the opener direction (pipeline/6_opener_direction.py) is
projected out of both banks and they are centred again. CKA = Kornblith et al.'s linear CKA (cka_reference.py, the
reference functions unchanged), conventional and debiased estimates. The paper's table prints the conventional values to
two decimals; it uses the opener-removed setting for rows 1, 3 and 4 and the raw setting for row 2 (0.86; opener-removed
0.87).

Inputs:  --run (2x2 outputs: activations/{think,answer}/<role>.pt or the layer-32 files of experiments/activation_rows.py,
         scores/{think,answer}/<role>.json), --opener
Output:  the table, printed.
Run (CPU, from the repo root; reads layer 32 of 4 x 275 activation archives):
  python experiments/persona_space/table_cka.py
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_space.cka_reference import gram_linear, cka
from experiments.persona_space.logprob_space import role_list

RUN = REPO / 'outputs/qwen3-32b/2x2'; L = 32
CELLS = {'T': ('prefill_only', 'think'), 'A': ('system', 'answer'), 'ST': ('system_prefill', 'think'), 'SA': ('system_prefill', 'answer')}
PAIRS = [('Prefill CoT vs system-prompt assistant', 'T', 'A'), ('System-prompt + prefill: think vs answer', 'ST', 'SA'),
         ('Thinking: prefill vs system-prompt + prefill', 'T', 'ST'), ('Assistant: system-prompt vs system-prompt + prefill', 'A', 'SA')]


def score3_mean(run, cond, span, role, layer=L):
    """mean layer activation (float64) over the role's rollouts judged 3 on the span that have an activation"""
    from experiments.activation_rows import rows
    data = rows(run, cond, span, role, layer)   # the full archive, or the layer file of the Hugging Face dataset
    scores = json.load(open(Path(run) / cond / 'scores' / span / f'{role}.json'))
    keys = [k for k in sorted(data) if scores.get(k) == 3]
    return np.stack([data[k].double().numpy() for k in keys]).mean(0)


def center(x):
    return x - x.mean(0, keepdims=True)


def prepare(x, opener=None):
    x = center(np.asarray(x, dtype=np.float64))
    if opener is not None: x = x - np.outer(x @ opener, opener)
    return center(x)


def table(banks, opener):
    """banks: {tag: (n_roles, hidden)}; opener: unit vector -> rows (pair, setting, conventional, debiased)"""
    rows = []
    for setting, o in (('raw', None), ('opener removed', opener)):
        X = {t: prepare(b, o) for t, b in banks.items()}
        for name, a, b in PAIRS:
            k, l = gram_linear(X[a]), gram_linear(X[b])
            rows.append((name, setting, float(cka(k, l)), float(cka(k, l, debiased=True))))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=str(RUN))
    ap.add_argument('--opener', default=str(RUN / 'opener_direction.pt'))
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / 'pipeline')); od = importlib.import_module('6_opener_direction')
    roles = role_list(a.roles)
    o = od.load_opener_direction(a.opener, L).double().numpy(); o /= np.linalg.norm(o)
    banks = {t: np.stack([score3_mean(a.run, c, s, r) for r in roles]) for t, (c, s) in CELLS.items()}
    print(f'{"Pairing":52} {"setting":15} {"CKA":>7} {"debiased":>9}')
    for name, setting, conv, deb in table(banks, o):
        print(f'{name:52} {setting:15} {conv:7.4f} {deb:9.4f}')


if __name__ == '__main__':
    main()
