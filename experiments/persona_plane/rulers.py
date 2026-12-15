"""Per-persona log-prob rulers of record (the rulers of Figure 12 and of every rated coordinate).

For each of the 275 personas and each question half (question_index % 2), four rulers from its RATED blocks
(logit_coords.rated_rulers): system-prompt, thinker, assistant and prefill (see logit_coords.py), eps 1e-9, clip +-10;
a ruler with fewer than 50 qualifying blocks over both halves is NaN. Then the neutral opener's push G_N is projected out
of the two thinking rulers under the weighted inner product (logit_coords.project_out); the answer rulers are unchanged.
Last, the planner coefficient c of each persona and half (logit_coords.planner_c): planner evidence = system-prompt
evidence - c x thinker evidence.

Inputs: --profiles, the folder of pipeline/7_profiles.py outputs for the system and prefill_only cells (per-rollout files
and, for prefill_only, the dense files) and the poles plain and prefilled.
Outputs in --out (default outputs/persona_plane/):
  rulers_raw/<role>.npy   (2 halves, 4 rulers, V) float16, before the G_N projection
  rulers/<role>.npy       the same with G_N projected out of rulers 0 and 1 (the rulers used downstream)
  thinking_weight.npz     G_N and the weight m of the inner product
  REFERENCE_COUNTS.json   qualifying blocks per persona, ruler and half
  GN_SHARES.json          per persona and half, the share of each thinking ruler's weighted squared length along G_N
  PLANNER_C.json          {role: {c: [half 0, half 1], wcos: [...]}}
Run (CPU, about 20 GB of profiles read): python experiments/persona_plane/rulers.py [--profiles DIR] [--out DIR]
Used by: coordinates.py (Figure 12), and the other experiments that read blocks on these rulers."""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import logit_coords as C

def one(r):
    S, O = C.load(C.ref_path(W['profiles'], 'system', r)), C.load(C.ref_path(W['profiles'], 'prefill_only', r))
    Dr, counts = C.rated_rulers(S, O, W['QP'], W['QN']); Dr = Dr.astype(np.float16)
    np.save(f"{W['out']}/rulers_raw/{r}.npy", Dr)
    G, sh = C.project_out(Dr.astype(np.float32), W['GN'], W['M']); G = G.astype(np.float16)
    np.save(f"{W['out']}/rulers/{r}.npy", G)
    return r, counts, sh, C.planner_c(G, W['M'])

W = {}
def init(profiles, out, GN, M):
    QP, QN = C.poles(profiles); W.update(profiles=profiles, out=out, GN=GN, M=M, QP=QP, QN=QN)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--out', default=C.OUT); ap.add_argument('--np', type=int, default=12)
    A = ap.parse_args(); t0 = time.time()
    for d in ('rulers_raw', 'rulers'): os.makedirs(f'{A.out}/{d}', exist_ok=True)
    roles = C.roles_with(A.profiles); print(f'{len(roles)} personas with system and prefill-only profiles', flush=True)
    GN, M, nP = C.opener_push_and_weight(A.profiles, roles); np.savez(f'{A.out}/thinking_weight.npz', GN=GN, m=M)
    print(f'G_N built; m from {nP} rated prefill-thinking profiles + the neutral-opener pole; {time.time() - t0:.0f}s', flush=True)
    CNT, SH, PC = {}, {}, {}
    with Pool(A.np, initializer=init, initargs=(A.profiles, A.out, GN, M)) as pool:
        for r, counts, sh, pc in pool.imap_unordered(one, roles): CNT[r], SH[r], PC[r] = counts, sh, pc
    for name, obj in (('REFERENCE_COUNTS', CNT), ('GN_SHARES', SH), ('PLANNER_C', PC)):
        json.dump({r: obj[r] for r in roles}, open(f'{A.out}/{name}.json', 'w'), indent=1)
    dropped = {r: [k[:-len('|dropped')] for k in CNT[r] if k.endswith('dropped')] for r in roles if any(k.endswith('dropped') for k in CNT[r])}
    v = lambda nm: [SH[r][f'{nm}|h{h}']['share'] for r in roles for h in (0, 1) if SH[r].get(f'{nm}|h{h}')]
    cs = np.array([PC[r]['c'] for r in roles])
    print(f'rulers with too few rated blocks: {dropped}')
    print(f"share along G_N, median over personas x halves: thinker {np.median(v('in')):.3f}, system-prompt {np.median(v('about')):.3f}")
    print(f'planner c: median {np.nanmedian(cs):+.3f}; done in {time.time() - t0:.0f}s')
