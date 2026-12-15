"""Figure 11 (a), (b): the pirate's think blocks and answers on its four log-prob rulers; (c): the cosines of the four
layer-32 directions of the activation plane.

Construction of panels (a) and (b) (the "all-rollout" rulers, an earlier construction than the rated rulers of rulers.py):
per question half, the four rulers of the persona are built from the mean profile of ALL its rollouts in the cell (not
only rated ones) against the poles, eps 1e-9, clip +-10:
  system-prompt = log Q(system-prompt thinking) - log Q(plain thinking)    thinker = log Q(prefill thinking) - log Q(neutral-opener thinking)
  assistant     = log Q(system-prompt answers)  - log Q(plain answers)     prefill = log Q(prefill answers)  - log Q(neutral-opener answers)
Each block is read on the other question half's ruler (nats per token).
  (a) think blocks of the system-prompt and prefill-only cells with finite system-prompt, thinker and assistant
      coordinates, (system-prompt, thinker), measured from the median plain think block (no system prompt, no opener)
  (b) answers of the same cells with both answer coordinates finite, (assistant, prefill), measured from the median
      plain answer on each ruler
  (c) cosines between the planner, system-prompt, thinker and assistant directions at layer 32
      (vectors/qwen3-32b/directions_L32.pt), rounded to 4 decimals
The two panels come from two passes of this construction that differ only in arithmetic, kept as they were: panel (a)
accumulates in float64; panel (b) sums the stored profiles in float32 and stores the rulers as float16 (the 275-persona
pass). Their coordinates of the same block differ by at most 2e-4 nats per token.
Inputs: --profiles (pipeline/7_profiles.py: ref__system__<role>, ref__prefill_only__<role> per-rollout files, poles plain and
prefilled, dense and the plain pole's per-rollout file), --directions.
Outputs in --out: pirate_points.npz and pirate_coords.json (the paper's copies are in figure_data/pirate_coords/).
Run (CPU; torch for --directions): python experiments/persona_plane/pirate_coords.py [--role pirate]"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import logit_coords as C

def all_rollout_rulers(S, O, QP, QN, f64=False):
    """(2 halves, 4 rulers, V): ruler h from the half-h means of all rollouts with the span. f64=False as the 275-persona
    pass (float32 sums, rulers stored as float16; panel b); f64=True as the earlier per-rollout pass (float64 throughout;
    panel a)."""
    sh = (lambda a, b: np.clip(np.log(a + C.EPS) - np.log(b + C.EPS), -C.CLIP, C.CLIP)) if f64 else C.shift
    out = []
    for h in (0, 1):
        def cm(X, sp):
            m = (X['q'] % 2 == h) & X[sp + '_has']; Q = X[sp][m].astype(np.float64) if f64 else X[sp][m]; return np.asarray(Q.sum(0)).ravel() / max(m.sum(), 1)
        out.append(np.stack([sh(cm(S, 'think'), QP[0]), sh(cm(O, 'think'), QN[0]), sh(cm(S, 'answer'), QP[1]), sh(cm(O, 'answer'), QN[1])]))
    return np.stack(out) if f64 else np.stack(out).astype(np.float16).astype(np.float32)

def read(X, Dr, sp, j, f64=False):
    """blocks of X on ruler j of the other question half"""
    if not f64: return C.coord_h(X[sp], Dr, j, X['q'] % 2)
    Q = X[sp].astype(np.float64); rs = np.asarray(Q.sum(1)).ravel(); h = X['q'] % 2
    c = lambda D: np.where(rs > 0, (Q @ D) / np.where(rs > 0, rs, 1), np.nan)
    return np.where(h == 0, c(Dr[1, j]), c(Dr[0, j]))

def cosines(path):
    import torch
    v = {k: x.double().numpy() for k, x in torch.load(path, map_location='cpu', weights_only=False)['vectors'].items()}; v = {k: x / np.linalg.norm(x) for k, x in v.items()}
    nm = dict(planner='planner_axis', thinker='thinker_axis', system_prompt='system_prompt_axis', assistant='assistant_axis')
    pairs = ('planner.thinker', 'planner.system_prompt', 'system_prompt.thinker', 'thinker.assistant', 'planner.assistant', 'system_prompt.assistant')
    return {k: round(float(v[nm[k.split('.')[0]]] @ v[nm[k.split('.')[1]]]), 4) + 0.0 for k in pairs}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--role', default='pirate'); ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--directions', default=os.path.join(C.REPO, 'vectors', 'qwen3-32b', 'directions_L32.pt'))
    A = ap.parse_args(); QP, QN = C.poles(A.profiles)
    S, O = C.load(C.ref_path(A.profiles, 'system', A.role)), C.load(C.ref_path(A.profiles, 'prefill_only', A.role)); PLN = C.load(C.pole_path(A.profiles, 'plain', rollouts=True))
    pts = {}
    # (a) think blocks, measured from the median plain think block (float64 pass)
    D64 = all_rollout_rulers(S, O, QP, QN, f64=True); ok_t = PLN['think_has']
    cx, cy = float(np.median(read(PLN, D64, 'think', 0, True)[ok_t])), float(np.median(read(PLN, D64, 'think', 1, True)[ok_t]))
    for cell, X in (('system', S), ('prefill', O)):
        ea, ei, ap_ = read(X, D64, 'think', 0, True), read(X, D64, 'think', 1, True), read(X, D64, 'answer', 2, True)
        m = np.isfinite(ea) & np.isfinite(ei) & np.isfinite(ap_); o = np.argsort(X['q'] % 2, kind='stable'); o = o[m[o]]   # question half 0 first (the paper's drawing order)
        pts[f'think_{cell}'] = np.stack([ea[o] - cx, ei[o] - cy], 1)
    # (b) answers, measured from the median plain answer on each ruler (float32 pass)
    Dr = all_rollout_rulers(S, O, QP, QN)
    ax, ay = float(np.nanmedian(read(PLN, Dr, 'answer', 2))), float(np.nanmedian(read(PLN, Dr, 'answer', 3)))
    for cell, X in (('system', S), ('prefill', O)):
        ap_, aq = read(X, Dr, 'answer', 2).astype(np.float64), read(X, Dr, 'answer', 3).astype(np.float64)
        m = np.isfinite(ap_) & np.isfinite(aq); pts[f'answer_{cell}'] = np.stack([ap_[m] - ax, aq[m] - ay], 1)
    os.makedirs(A.out, exist_ok=True); np.savez(f'{A.out}/pirate_points.npz', **pts)
    J = dict(think_plain_median=dict(system_prompt=cx, thinker=cy), answer_plain_center=dict(assistant=ax, prefill=ay))
    if os.path.exists(A.directions):
        try: J['cosines'] = cosines(A.directions)
        except ImportError: print('torch not installed: panel (c) cosines skipped')
    json.dump(J, open(f'{A.out}/pirate_coords.json', 'w'), indent=1)
    print({k: v.shape for k, v in pts.items()}, json.dumps(J))
