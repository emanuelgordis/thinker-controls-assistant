"""Rated mean profiles (rated references) of every persona, cell and span, from the dense sums of pipeline/7_profiles.py.

A span's rated profile is the mean over the persona's blocks whose span was judged 3 (both stored halves). For
system-prompt thinking the rule is "judged 2 or 3": the blocks judged 2 are added from the per-rollout file, each top-K
profile renormalised to 1 (logit_coords.rated_profile).
Inputs: --profiles (dense and per-rollout files of the system, prefill_only and system_prefill cells).
Outputs in --out (default outputs/persona_plane/rated_sums/): <cell>__<role>.npz with think, answer (float32 mean
profiles; NaN if no block qualifies), n_think, n_answer, and for system thinking the count and top-K coverage of the
blocks judged 2; RATED_SUMS_COUNTS.json beside the folder.
Used by: persona_words.py (Figure 8: the vampire's and the pirate's prefill thinking).
Run (CPU): python experiments/persona_plane/rated_sums.py [--profiles DIR] [--out DIR]"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import logit_coords as C

def one(a):
    profiles, out, cell, r = a; res = {}
    for sp in ('think', 'answer'):
        p, n, extra = C.rated_profile(C.ref_path(profiles, cell, r, rollouts=False), C.ref_path(profiles, cell, r), cell, sp)
        res[sp] = p; res[f'n_{sp}'] = n; res.update(extra)
    np.savez(f'{out}/{cell}__{r}.npz', **res); return cell, r, {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--out', default=os.path.join(C.OUT, 'rated_sums')); ap.add_argument('--np', type=int, default=8)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    jobs = [(A.profiles, A.out, c, r) for c in C.CELLS for r in C.roles_with(A.profiles, (c,))]
    with Pool(A.np) as pool: res = pool.map(one, jobs)
    R = {}
    for c, r, o in res: R.setdefault(c, {})[r] = o
    json.dump(R, open(os.path.join(os.path.dirname(os.path.abspath(A.out)), 'RATED_SUMS_COUNTS.json'), 'w'), indent=0)
    for c in R:
        for sp in ('think', 'answer'):
            v = [R[c][r][f'n_{sp}'] for r in R[c]]; print(c, sp, 'blocks per persona: min', min(v), 'median', int(np.median(v)), 'below 50:', [r for r in R[c] if R[c][r][f'n_{sp}'] < 50])
