#!/usr/bin/env python3
"""The opener direction in log-probability space (two arms), removed from the thinking bank of Figure 6's log-prob row.

Prefilling any opener into the thinking block shifts the model's next-token distribution in a way of its own, whatever
persona the opener carries. This is that shift measured on the default (no system prompt) with the two persona-neutral
openers, the log-prob counterpart of pipeline/6_opener_direction.py:

  Q_plain, Q_terra, Q_natural   mean thinking profiles of the default with no opener, with the matched neutral openers
                                (data/roles/openers/default_prefilled.json) and with the natural-register neutral openers
                                (data/roles/openers_pole_natural), over all their blocks
  G_T = clip(log(Q_terra + 1e-9) - log(Q_plain + 1e-9), +-10);  G_N the same for Q_natural
  m   = (Q_plain + Q_terra + Q_natural + c) / 4, c = mean over roles of the role's prefill_only thinking profile over its
        blocks judged 3 (roles with at least 50 such blocks)
  G   = unit(unit(G_T) + unit(G_N)), units in the weighted norm |a|_m = sqrt(sum_w m(w) a(w)^2)

Every mean here is over the per-rollout (top-99.5%-mass) profiles of the .rollouts.npz files, in float64; the role means
are kept as float32, as in the run that made the figure.

Inputs:  --profiles  ref__prefill_only__<role>.rollouts.npz, pole__plain.rollouts.npz, pole__prefilled.rollouts.npz
         --natural   the natural-opener pole's .rollouts.npz (pole:natural of 7_profiles.py --poles; default in --profiles)
Output:  --out .npz with g (float64, V), m, the two arm shifts' weighted cosine, roles, n_rated, ok_rated.
Run (CPU, from the repo root; reads every prefill_only per-rollout file once):
  python experiments/persona_space/opener_logprob_direction.py
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_plane.logit_coords import ref_path, pole_path, V, EPS, CLIP, MIN_BLOCKS, PROFILES
from experiments.persona_space.logprob_space import role_list


def load_think(path):
    """the think-span sparse profiles of a .rollouts.npz, plus each block's think score (None = unscored)"""
    d = np.load(path); idx = json.loads(str(d['index'])); off = d['think_prof_off'].astype(np.int64)
    return dict(ids=d['think_prof_ids'].astype(np.int64), vals=d['think_prof_vals'].astype(np.float64), off=off, nb=len(idx),
                has=np.diff(off) > 0, score=[m.get('score_think') for m in idx])


def mean_of(f, mask):
    """mean of the blocks' sparse profiles over the blocks in mask (blocks without a think span skipped) -> (mean, n)"""
    m = mask & f['has']; seg = np.repeat(m, np.diff(f['off']))
    return np.bincount(f['ids'][seg], f['vals'][seg], minlength=V) / max(int(m.sum()), 1), int(m.sum())


def shift(a, b):
    return np.clip(np.log(a + EPS) - np.log(b + EPS), -CLIP, CLIP)


def build(profiles, natural, roles):
    rated = np.zeros((len(roles), V), np.float32); n_rated = np.zeros(len(roles), int)
    for i, r in enumerate(roles):
        f = load_think(ref_path(profiles, 'prefill_only', r))
        rated[i], n_rated[i] = mean_of(f, np.array([s == 3 for s in f['score']]))
        if i % 50 == 0: print(f'{i}/{len(roles)} {r}: {n_rated[i]} blocks judged 3', flush=True)
    Q = {}
    for name, path in (('plain', pole_path(profiles, 'plain', rollouts=True)), ('terra', pole_path(profiles, 'prefilled', rollouts=True)), ('natural', natural)):
        f = load_think(path); Q[name], n = mean_of(f, np.ones(f['nb'], bool)); print(f'pole {name}: {n} blocks', flush=True)
    ok = n_rated >= MIN_BLOCKS; cent = rated[ok].mean(0)
    m = (Q['plain'] + Q['terra'] + Q['natural'] + cent) / 4
    unit = lambda a: a / np.sqrt(float((m * a * a).sum()))
    GT, GN = shift(Q['terra'], Q['plain']), shift(Q['natural'], Q['plain'])
    g = unit(unit(GT) + unit(GN))
    cos_arms = float((m * GT * GN).sum() / np.sqrt((m * GT * GT).sum() * (m * GN * GN).sum()))
    return dict(g=g, m=m, cos_arms_weighted=cos_arms, roles=np.array(roles), n_rated=n_rated, ok_rated=ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--profiles', default=PROFILES)
    ap.add_argument('--natural', default='', help="default: <--profiles>/pole__natural.rollouts.npz")
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/opener_logprob_direction.npz'))
    a = ap.parse_args()
    out = build(a.profiles, a.natural or pole_path(a.profiles, 'natural', rollouts=True), role_list(a.roles))
    print('roles with >= %d blocks judged 3: %d; weighted cosine of the two arms %.3f' % (MIN_BLOCKS, out['ok_rated'].sum(), out['cos_arms_weighted']))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez(a.out, **out); print('wrote', a.out)


if __name__ == '__main__':
    main()
