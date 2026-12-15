#!/usr/bin/env python3
"""Permutation nulls for role-order agreement (Figure 6 greys row-1 values below the largest of these).

For each of four of our persona banks, the family-wise 95th percentile of |Spearman| between its roles' loadings on
PC1-10 and the loadings of Lu et al.'s released Qwen3-32B role vectors on their PC1-10, with the role labels of the
released bank shuffled: per permutation, the largest |rho| over the 10 x 10 grid of PC pairs; 2,000 permutations.

Banks (275 roles; K = 10 PCs; loading = cosine of the centred role vector with the PC):
  released          Lu et al.'s role vectors at layer 32, mean-centred PCA
  activations       our role vectors (pipeline/4_vectors.py) at layer 32, mean-centred PCA:
                    prefill_only / think and system / answer (no opener removal)
  log-prob          log(mean profile over blocks judged 3), floor 1e-9, float32; weighted PCA in m = (persona centroid +
                    pole) / 2 with poles plain (prefill_only / think) and sysdefault (system / answer); weighted cosines
PC signs do not change |rho|, so the banks are left unsigned.

The random stream is the one the paper's numbers came from: one generator (seed 20261106), banks in the order above;
after each bank's 2,000 permutations the generator is advanced past the 40,000 persona-bootstrap draws that the original
analysis spent there on confidence intervals the paper does not use, so the printed nulls equal the paper's exactly.

Inputs:  --run (2x2 role vectors), --profiles (7_profiles.py), --released: the qwen-3-32b folder of Lu et al.'s released
         vectors (huggingface dataset lu-christina/assistant-axis-vectors; role_vectors/<role>.pt)
Output:  --out JSON {bank: null_95} (think_vs_answer.py copies it into strip_values.json as role_order_null_95)
Run (CPU, from the repo root):  python experiments/persona_space/ordering_nulls.py --released <path>/qwen-3-32b
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_plane.logit_coords import EPS, PROFILES
from experiments.persona_space.logprob_space import role_list, rated_profiles, pole_profile
from experiments.persona_space.think_vs_answer import role_vectors, RUN, L, K

SEED, NP, NB = 20261106, 2000, 2000
BANKS = [('activations, prefill think', 'prefill_only', 'think', None), ('activations, system answer', 'system', 'answer', None),
         ('log-prob, prefill think', 'prefill_only', 'think', 'plain'), ('log-prob, system answer', 'system', 'answer', 'sysdefault')]


def act_cos(X):
    C = X - X.mean(0); Vt = np.linalg.svd(C, full_matrices=False)[2][:K]
    return (C @ Vt.T) / np.linalg.norm(C, axis=1, keepdims=True)


def log_cos(P, pp, roles):
    m = (np.mean([P[r] for r in roles], 0) + pp) / 2; m = (m / m.sum()).astype(np.float32); sm = np.sqrt(m)
    Lg = np.stack([np.log(np.maximum(P[r], EPS)).astype(np.float32) for r in roles])
    C = (Lg - Lg.mean(0)) * sm; Vt = np.linalg.svd(C, full_matrices=False)[2][:K]
    return (C @ Vt.T) / np.linalg.norm(C, axis=1, keepdims=True)


def zranks(M):
    r = np.apply_along_axis(rankdata, 0, M); return (r - r.mean(0)) / r.std(0)


def nulls(banks, released_cos, seed=SEED, n_perm=NP, n_boot_skip=2 * K * NB):
    """banks: [(name, cos loadings (n, K))] in order -> {name: 95th percentile of the per-permutation max |rho|}"""
    rng = np.random.default_rng(seed); za = zranks(released_cos); n = len(za); out = {}
    for name, cos in banks:
        zb = zranks(cos); mx = []
        for _ in range(n_perm):
            G = zb.T @ za[rng.permutation(n)] / n; mx.append(np.abs(G).max())
        for _ in range(n_boot_skip):
            rng.integers(n, size=n)
        out[name] = float(np.percentile(mx, 95))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=str(RUN))
    ap.add_argument('--profiles', default=PROFILES)
    ap.add_argument('--released', required=True, help="the qwen-3-32b folder of lu-christina/assistant-axis-vectors")
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/ordering_nulls.json'))
    a = ap.parse_args()
    import torch
    roles = role_list(a.roles)
    released = np.stack([torch.load(Path(a.released) / 'role_vectors' / f'{r}.pt', map_location='cpu', weights_only=False)[L].float().numpy().astype(np.float64) for r in roles])
    banks = []
    for name, cond, span, pole in BANKS:
        if pole is None:
            banks.append((name, act_cos(role_vectors(a.run, cond, span, roles))))
        else:
            P = rated_profiles(a.profiles, cond, span, roles); assert len(P) == len(roles), (name, len(P))
            banks.append((name, log_cos(P, pole_profile(a.profiles, pole, span), roles)))
        print('bank', name, flush=True)
    out = nulls(banks, act_cos(released))
    print(json.dumps(out, indent=1)); Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
