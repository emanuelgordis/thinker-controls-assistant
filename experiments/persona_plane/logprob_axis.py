"""The log-probability assistant axis, built like the activation axis of pipeline/5_axis.py.

Persona vector = log of the persona's mean next-token profile over its blocks judged 3 (at least 50; dense sums, both
stored halves), floored at 1e-9; default = log of the pole's profile; axis = default - mean of the persona vectors.
A persona's coordinate is its profile's expected log-ratio on the unit axis (coord_elr = profile . u; coord_log =
log-vector . u is the upstream-style projection). Families (cell / span / pole): system with the sysdefault pole,
prefill_only with the plain and the neutral-opener (prefilled) poles, system_prefill with sysdefault; think and answer.
With --run, each family is compared with the activation axis of the same cell and span at layer 32 (5_axis.py's
axis_<span>.pt and 4_vectors.py's role vectors): act_coords = role vector . unit activation axis, and Spearman rho.

Inputs: --profiles (pipeline/7_profiles.py: dense ref__<cell>__<role>.npz for the 275 roles, pole__{plain,sysdefault,
prefilled}.npz), optional --run (the 2x2 run folder with <cell>/axis_<span>.pt and <cell>/vectors/<span>/<role>.pt).
Outputs in --out (default outputs/persona_plane/logprob_axis/): axis__<cell>__<span>__<pole>.npz (axis, u, centroid,
pole, roles, pc1_dir, pc2_dir; eps 1e-9) and RESULTS.json (per family: roles kept, explained variance, |cos| with PC1,
persona coordinates, activation coordinates and rho).
Used by: ordering.py (Figure 9's assistant-axis rho uses family system/answer/sysdefault); the capped-run coordinate of
the harm study reads axis__system__answer__sysdefault.npz.
Run (CPU; torch only with --run): python experiments/persona_plane/logprob_axis.py [--profiles DIR] [--run DIR] [--out DIR]"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.stats import spearmanr
import logit_coords as C

SPAN = {'think': 0, 'answer': 1}; MIN = 50; LAYER = 32; EPS = 1e-9
FAMS = [('system', 'sysdefault'), ('prefill_only', 'plain'), ('prefill_only', 'prefilled'), ('system_prefill', 'sysdefault')]

def act_axis(run, cond, span, roles):
    import torch
    ax = torch.load(f'{run}/{cond}/axis_{span}.pt', map_location='cpu', weights_only=False).float().numpy()[LAYER]
    vec = {r: torch.load(f'{run}/{cond}/vectors/{span}/{r}.pt', map_location='cpu', weights_only=False)['vector'].float().numpy()[LAYER]
           for r in roles + ['default'] if os.path.exists(f'{run}/{cond}/vectors/{span}/{r}.pt')}
    rebuilt = vec['default'] - np.mean([vec[r] for r in roles if r in vec], 0)
    cos_stored = float(rebuilt @ ax / np.linalg.norm(rebuilt) / np.linalg.norm(ax))
    u = ax / np.linalg.norm(ax); return {r: float(vec[r] @ u) for r in roles if r in vec}, cos_stored

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--run', default='', help='2x2 run folder (activation comparison; needs torch)')
    ap.add_argument('--out', default=os.path.join(C.OUT, 'logprob_axis')); A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); t0 = time.time()
    ROLES = C.roles_with(A.profiles, ('system',)); assert len(ROLES) == 275, len(ROLES)
    CACHE = {(cond, r): C.load_sums(C.ref_path(A.profiles, cond, r, rollouts=False)) for cond in ('system', 'prefill_only', 'system_prefill') for r in ROLES}
    POLE = {k: C.load_sums(C.pole_path(A.profiles, k)) for k in ('plain', 'sysdefault', 'prefilled')}
    RES = {'roles': ROLES, 'families': {}}
    for cond, pole in FAMS:
        for span, si in SPAN.items():
            key = f'{cond}/{span}/{pole}'; fam = {}; P = {}
            for r in ROLES:
                p, k = C.prof(*CACHE[(cond, r)], si, [0], [0, 1])
                if k >= MIN: P[r] = p
            keep = sorted(P); fam['n_roles'] = len(keep); fam['dropped'] = [r for r in ROLES if r not in P]
            pp, npole = C.prof(*POLE[pole], si, [2], [0, 1]); fam['n_pole'] = npole
            L = np.stack([np.log(np.maximum(P[r], EPS)) for r in keep]).astype(np.float32)   # persona log vectors
            d = np.log(np.maximum(pp, EPS)).astype(np.float32); cen = L.mean(0); axis = d - cen; u = axis / np.linalg.norm(axis)
            X = L - cen; U, S, Vt = np.linalg.svd(X, full_matrices=False); pc1 = Vt[0]; evr = (S**2 / (S**2).sum())[:3]
            out = dict(axis_norm=float(np.linalg.norm(axis)), cos_pc1=float(abs(pc1 @ u)), evr=evr.tolist(), pole_coord_log=float(d @ u), pole_coord_elr=float(pp @ u),
                       coord_log={r: float(L[i] @ u) for i, r in enumerate(keep)}, coord_elr={r: float(P[r] @ u) for r in keep}, pc1=(X @ pc1).tolist(), pc2=(X @ Vt[1]).tolist())
            np.savez(f'{A.out}/axis__{cond}__{span}__{pole}.npz', axis=axis, u=u, centroid=cen, pole=d, roles=np.array(keep), pc1_dir=pc1, pc2_dir=Vt[1])
            fam['eps'] = {'1e-09': out}; fam['keep'] = keep
            if A.run:
                acts, cos_stored = act_axis(A.run, cond, span, ROLES); fam['act_axis_rebuilt_vs_stored_cos'] = cos_stored; fam['act_coords'] = acts
                both = [r for r in keep if r in acts]; fam['n_act_overlap'] = len(both)
                for k in ('coord_log', 'coord_elr'): fam[f'spearman_{k}_vs_act'] = float(spearmanr([out[k][r] for r in both], [acts[r] for r in both]).correlation)
            RES['families'][key] = fam
            print(key, f"personas {len(keep)}, |cos| with PC1 {out['cos_pc1']:.3f}, PC1 share {out['evr'][0]:.3f}" + (f", rho with the activation axis {fam['spearman_coord_elr_vs_act']:.3f}" if A.run else ''), flush=True)
    json.dump(RES, open(f'{A.out}/RESULTS.json', 'w')); print(f'done, {time.time() - t0:.0f}s')
