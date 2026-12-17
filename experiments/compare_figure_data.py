#!/usr/bin/env python3
"""Compare the figure data that experiments/recompute.sh regenerated with the copy shipped in the repo, and print Tables 3-5.

Every number of each file is compared with the paper's copy in figure_data/; a file passes when its keys, rows and text
match and every number agrees to a relative 1e-6. A file the recompute did not write is reported missing. Tables 3-5 are
printed from the recompute logs and outputs next to the paper's values.

  python experiments/compare_figure_data.py
"""
import csv, json, math, os, sys
import numpy as np

E = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIG = os.path.join(E, 'figure_data')
PAIRS = [
    ('outputs/persona_space/persona_space_values.json', 'persona_space/persona_space_values.json'),
    ('outputs/persona_space/fig1_lp_proj.json', 'overview/fig1_lp_proj.json'),
    ('outputs/persona_space/fig1_plane_roles.json', 'overview/fig1_plane_roles.json'),
    ('outputs/persona_space/strip_values.json', 'order_think_answer/strip_values.json'),
    ('outputs/persona_space/pronoun_clusters2.json', 'pronouns/pronoun_clusters2.json'),
    ('outputs/persona_plane/word_probs.json', 'persona_words/word_probs.json'),
    ('outputs/persona_plane/ordering.json', 'order_act_logprob/ordering.json'),
    ('outputs/persona_plane/pirate_coords.json', 'pirate_coords/pirate_coords.json'),
    ('outputs/persona_plane/pirate_points.npz', 'pirate_coords/pirate_points.npz'),
    ('outputs/persona_plane/evidence_bins.json', 'evidence/evidence_bins.json'),
] + [(f'outputs/figure_data/{f}', f) for f in (
    'ab_mixtures/pairs.csv', 'ab_mixtures/baselines.csv', 'ab_systhink/pairs.csv', 'ab_systhink/baselines.csv',
    'ab_belief/ab_belief_points.json', 'ab_belief_prefill/belief_state.json', 'additivity_prior/pairs.csv',
    'belief_last_prompt/map_match.json', 'belief_last_prompt/pc1_prediction.json', 'belief_through_cot/map_match.json',
    'ragebait/ragebait.json')]


class Diff:
    def __init__(self):
        self.n, self.max_abs, self.max_rel, self.other, self.where = 0, 0.0, 0.0, [], None

    def num(self, a, b, path):
        self.n += 1
        if a is None or b is None:
            if a is not b: self.other.append((path, a, b))
            return
        a, b = float(a), float(b)
        if math.isnan(a) or math.isnan(b):
            if not (math.isnan(a) and math.isnan(b)): self.other.append((path, a, b))
            return
        d = abs(a - b); r = d / max(abs(a), abs(b), 1e-12)
        if d > self.max_abs: self.max_abs = d
        if r > self.max_rel: self.max_rel, self.where = r, (path, a, b)


def isnum(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def walk(a, b, path, D):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b): D.other.append((path, 'keys differ', sorted(set(a) ^ set(b))[:5]))
        for k in sorted(set(a) & set(b), key=str): walk(a[k], b[k], f'{path}/{k}', D)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): D.other.append((path, 'length', len(a), len(b))); return
        for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f'{path}[{i}]', D)
    elif (isnum(a) or a is None) and (isnum(b) or b is None):
        D.num(a, b, path)
    elif a != b:
        D.other.append((path, a, b))


def fl(x):
    try: return float(x)
    except ValueError: return None


def compare(new, old):
    D = Diff()
    if new.endswith('.json'):
        walk(json.load(open(new)), json.load(open(old)), '', D)
    elif new.endswith('.csv'):
        A, B = list(csv.reader(open(new))), list(csv.reader(open(old)))
        if A[0] != B[0]: D.other.append(('header', A[0], B[0]))
        if len(A) != len(B): D.other.append(('rows', len(A), len(B)))
        for i, (ra, rb) in enumerate(zip(A[1:], B[1:])):
            for j, (x, y) in enumerate(zip(ra, rb)):
                if fl(x) is not None and fl(y) is not None: D.num(fl(x), fl(y), f'row{i}/{B[0][j]}')
                elif x != y: D.other.append((f'row{i}/{B[0][j]}', x, y))
    elif new.endswith('.npz'):
        za, zb = np.load(new, allow_pickle=True), np.load(old, allow_pickle=True)
        if set(za.files) != set(zb.files): D.other.append(('keys', sorted(set(za.files) ^ set(zb.files))))
        for k in sorted(set(za.files) & set(zb.files)):
            x, y = za[k], zb[k]
            if x.shape != y.shape: D.other.append((k, 'shape', x.shape, y.shape)); continue
            if x.dtype.kind in 'fiu' and y.dtype.kind in 'fiu':
                for i, (p, q) in enumerate(zip(x.ravel(), y.ravel())): D.num(p, q, f'{k}[{i}]')
            elif not np.array_equal(x, y): D.other.append((k, 'differs'))
    return D


PAPER = {
    'Table 3 (judged 3, % of rollouts; thinking / answer)': 'system 13 / 73, prefill only 79 / 22, system + prefill 96 / 95',
    'Table 4 (CKA, opener removed)': 'prefill CoT vs system-prompt assistant 0.65; system + prefill think vs answer 0.86; '
                                     'thinking prefill vs system + prefill 0.93; assistant system vs system + prefill 0.95',
    'Table 5 (top-1 / top-5 %; logits, activations)': 'prefill CoT 61/81, 46/69; system-prompt CoT 51/63, 43/57; '
                                                      'assistant 49/66, 38/56',
}


def tables():
    logs = os.path.join(E, 'outputs', 'recompute_logs')
    for (name, ref), src in zip(PAPER.items(), ('table_judged3.log', 'table_cka.log', None)):
        print(f'\n{name}\n  paper: {ref}')
        if src:
            p = os.path.join(logs, src)
            print(open(p).read().rstrip() if os.path.exists(p) else f'  (no {p})')
        else:
            p = os.path.join(E, 'outputs', 'persona_plane', 'blind_id.json')
            print(json.dumps(json.load(open(p)), indent=1) if os.path.exists(p) else f'  (no {p})')


def report(new, old):
    """one line: whether file `new` matches the shipped `old` (paths as given); returns True if it does"""
    if not os.path.exists(new):
        print(f'MISSING  {os.path.relpath(old, ORIG):45s} (no {os.path.relpath(new, E)})'); return False
    D = compare(new, old)
    ok = not D.other and D.max_rel <= 1e-6
    print(f'{"same   " if ok else "DIFFERS"}  {os.path.relpath(old, ORIG):45s} {D.n:6d} numbers, max |diff| {D.max_abs:.2e}, '
          f'max rel {D.max_rel:.2e}' + ('' if ok else f'  worst {D.where}  other {D.other[:3]}'))
    return ok


def main():
    bad = sum(not report(os.path.join(E, new), os.path.join(ORIG, old)) for new, old in PAIRS)
    print('files that differ or are missing:', bad)
    tables()


if __name__ == '__main__':
    main()
