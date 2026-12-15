#!/usr/bin/env python3
"""Figure 5: the thinking and answer persona spaces in log-probability space (PC1-3 and the assistant axis).

What it computes (Qwen3-32B, the 275 roles; next-token profiles from pipeline/7_profiles.py):
  persona vector  log(mean next-token profile) over the role's blocks judged 3 on that span (at least 50), floor 1e-9.
                  Answer space: system / answer (system prompt). Thinking space: prefill_only / think (opener).
  default         log of the pole's profile over all its blocks: sysdefault (answer space; the Assistant) and
                  prefilled (thinking space; the neutral opener, the Thinker).
  opener push     G_N = clip(log prefilled - log plain, +-10) on the thinking span (plain = no system prompt, no opener).
                  It is projected out of every vector of a space (its personas, the other space's personas, both
                  defaults) under that space's weighted inner product <a, b>_m = sum_w m(w) a(w) b(w), before centring.
  weighted PCA    m = (mean persona profile + the space's default profile) / 2, normalised to sum 1; SVD of the
                  centred log vectors times sqrt(m); each PC signed so that the space's default loads positively.
  assistant axis  the space's default minus its persona mean.
  loadings        weighted cosine of (vector - this space's persona mean) with the direction. The other space's
                  personas and default are centred on this space's mean too.
Every array is float32, as in the run that made the figure.

The helpers (rated profiles, G_N, its removal, weighted cosine) are also used by fig1_lp_proj.py.

Inputs:  --profiles  ref__{system,prefill_only}__<role>.npz and pole__{plain,prefilled,sysdefault}.npz (7_profiles.py)
         --roles     data/roles/role_list.json
Output:  --out JSON in the layout of figure_data/persona_space/persona_space_values.json (figures/persona_space.py
         draws it; that file is this script's output for the paper's profiles).
Run (CPU, from the repo root; about 10 GB of memory):
  python experiments/persona_space/logprob_space.py
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_plane.logit_coords import load_sums, prof, ref_path, pole_path, SPAN, MIN_BLOCKS, EPS, PROFILES

# (space, condition, span, cross space, cross condition, cross span)
SPACES = [('answer', 'system', 'answer', 'thinking', 'prefill_only', 'think'),
          ('thinking', 'prefill_only', 'think', 'answer', 'system', 'answer')]
POLE_OF = {('system', 'answer'): 'sysdefault', ('prefill_only', 'think'): 'prefilled'}


def role_list(path=REPO / 'data/roles/role_list.json'):
    return sorted(json.load(open(path)))


def rated_profiles(profiles, cond, span, roles):
    """{role: mean profile over its blocks judged 3 on `span` (dense sums, both halves)} for roles with >= MIN_BLOCKS"""
    out = {}
    for r in roles:
        p = ref_path(profiles, cond, r, rollouts=False)
        if p is None: continue
        q, n = prof(*load_sums(p), SPAN[span], [0], [0, 1])
        if n >= MIN_BLOCKS: out[r] = q
    return out


def pole_profile(profiles, name, span):
    """a pole's mean profile over all its (unscored) blocks"""
    return prof(*load_sums(pole_path(profiles, name)), SPAN[span], [2], [0, 1])[0]


def opener_push(profiles):
    """G_N = clip(log Q(prefilled thinking) - log Q(plain thinking), +-10), float32"""
    return np.clip(np.log(pole_profile(profiles, 'prefilled', 'think') + 1e-9) - np.log(pole_profile(profiles, 'plain', 'think') + 1e-9),
                   -10.0, 10.0).astype(np.float32)


def remove_push(vecs, g, m):
    """project g out of each log vector under <a, b>_m"""
    gg = float((m * g * g).sum())
    return [(x - (float((m * x * g).sum()) / gg) * g).astype(np.float32) for x in vecs]


def logv(p):
    return np.log(np.maximum(p, EPS)).astype(np.float32)


def wcos(x, d, m):
    return float((m * x * d).sum() / np.sqrt((m * x * x).sum() * (m * d * d).sum()))


def space(profiles, roles, g, cond, span, ccond, cspan, n_pcs=3):
    """one persona space: PC1..n_pcs and the assistant axis, with the other space's personas and default projected on"""
    P, CP = rated_profiles(profiles, cond, span, roles), rated_profiles(profiles, ccond, cspan, roles)
    pp, cpp = pole_profile(profiles, POLE_OF[(cond, span)], span), pole_profile(profiles, POLE_OF[(ccond, cspan)], cspan)
    roles = sorted(set(P) & set(CP))
    m = (np.mean([P[r] for r in roles], 0) + pp) / 2; m = (m / m.sum()).astype(np.float32); sm = np.sqrt(m)
    pr = remove_push([logv(P[r]) for r in roles] + [logv(CP[r]) for r in roles] + [logv(pp), logv(cpp)], g, m); n = len(roles)
    L, CL, d, cd = pr[:n], pr[n:2 * n], pr[-2], pr[-1]
    X = np.stack(L); mean = X.mean(0)
    U, S, Vt = np.linalg.svd((X - mean) * sm, full_matrices=False)
    dirs = [Vt[k] / np.maximum(sm, 1e-30) for k in range(n_pcs)]
    for k in range(n_pcs):
        if (m * (d - mean) * dirs[k]).sum() < 0: dirs[k] = -dirs[k]
    names = [f'PC{k + 1}' for k in range(n_pcs)] + ['assistant_axis']
    dirs.append(d - mean)
    comps = [dict(name=nm, values=[wcos(x - mean, u, m) for x in L], cross_values=[wcos(x - mean, u, m) for x in CL],
                  default=wcos(d - mean, u, m), cross_default=wcos(cd - mean, u, m)) for nm, u in zip(names, dirs)]
    return dict(roles=roles, explained=[float(x) for x in (S ** 2 / (S ** 2).sum())[:n_pcs]], components=comps)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--profiles', default=PROFILES)
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/persona_space_values.json'))
    a = ap.parse_args()
    roles = role_list(a.roles); g = opener_push(a.profiles); out = {}
    for sp, cond, span, csp, ccond, cspan in SPACES:
        s = space(a.profiles, roles, g, cond, span, ccond, cspan)
        out[sp] = dict(cross_space=csp, condition=cond, span=span, cross_condition=ccond, cross_span=cspan, **s)
        print(sp, 'roles', len(s['roles']), 'explained', [round(x, 3) for x in s['explained']],
              'default', [round(c['default'], 3) for c in s['components']], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, 'w')); print('wrote', a.out)


if __name__ == '__main__':
    main()
