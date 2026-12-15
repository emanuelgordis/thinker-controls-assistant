#!/usr/bin/env python3
"""Figure 1, bottom sheet: the assistant persona space in log-probability space, with the thinking projected onto it.

The space is Figure 5's answer space (logprob_space.py: system / answer personas, sysdefault default, opener push G_N
removed under the answer space's weight m, weighted PCA), here with its first two PCs. Coordinates are weighted cosines
with each PC after centring on the persona mean. Projected onto it:
  thinker   each role's thinking after its opener (prefill_only / think, blocks judged 3)
  planner   each role's thinking under its system prompt (system / think, blocks judged 3, roles with at least 50)
  asst, thinker_pole   the Assistant (sysdefault answers) and the Thinker (thinking after the neutral opener)
  demon_ans the demon's answers judged 3 in the system and prefill_only cells (the figure's two examples)

Inputs:  --profiles (as logprob_space.py, plus ref__system__<role>.npz think spans)
Output:  --out JSON = figure_data/overview/fig1_lp_proj.json (roles_a, thinker, planner, asst, thinker_pole, demon_ans);
         figures/overview_svg.py draws it with fig1_plane_roles.json.
Run (CPU, from the repo root):  python experiments/persona_space/fig1_lp_proj.py
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_space.logprob_space import (role_list, rated_profiles, pole_profile, opener_push, remove_push, logv, wcos,
                                                     load_sums, prof, ref_path, PROFILES)


def build(profiles, roles):
    g = opener_push(profiles)
    P, pp = rated_profiles(profiles, 'system', 'answer', roles), pole_profile(profiles, 'sysdefault', 'answer')
    CP, cpp = rated_profiles(profiles, 'prefill_only', 'think', roles), pole_profile(profiles, 'prefilled', 'think')
    roles = sorted(set(P) & set(CP))
    SP = rated_profiles(profiles, 'system', 'think', roles); sr = sorted(SP)
    DA = {c: prof(*load_sums(ref_path(profiles, c, 'demon', rollouts=False)), 1, [0], [0, 1])[0] for c in ('system', 'prefill_only')}
    m = (np.mean([P[r] for r in roles], 0) + pp) / 2; m = (m / m.sum()).astype(np.float32); sm = np.sqrt(m)
    vecs = [logv(P[r]) for r in roles] + [logv(CP[r]) for r in roles] + [logv(SP[r]) for r in sr] + [logv(pp), logv(cpp), logv(DA['system']), logv(DA['prefill_only'])]
    pr = remove_push(vecs, g, m); n, ns = len(roles), len(sr)
    L = dict(zip(roles, pr[:n])); CL = dict(zip(roles, pr[n:2 * n])); SL = dict(zip(sr, pr[2 * n:2 * n + ns])); d, cd, da_s, da_p = pr[2 * n + ns:]
    X = np.stack([L[r] for r in roles]); mean = X.mean(0)
    U, S, Vt = np.linalg.svd((X - mean) * sm, full_matrices=False)
    comps = [Vt[k] / np.maximum(sm, 1e-30) for k in range(2)]
    for k in range(2):
        if (m * (d - mean) * comps[k]).sum() < 0: comps[k] = -comps[k]
    w = lambda x: [wcos(x - mean, comps[k], m) for k in range(2)]
    return dict(roles_a={r: w(L[r]) for r in roles}, thinker={r: w(CL[r]) for r in roles}, planner={r: w(SL[r]) for r in sr},
                asst=w(d), thinker_pole=w(cd), demon_ans={'system': w(da_s), 'prefill_only': w(da_p)})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--profiles', default=PROFILES)
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/fig1_lp_proj.json'))
    a = ap.parse_args()
    out = build(a.profiles, role_list(a.roles))
    for k in ('roles_a', 'thinker', 'planner'):
        x = np.array(list(out[k].values())); print(k, len(x), 'PC1 mean %.3f  PC2 mean %.3f' % (x[:, 0].mean(), x[:, 1].mean()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, 'w')); print('wrote', a.out)


if __name__ == '__main__':
    main()
