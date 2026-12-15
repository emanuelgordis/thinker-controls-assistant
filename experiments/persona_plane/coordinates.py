"""Every block of Figure 12 read on its persona's rulers (rulers.py, the neutral opener's push removed), in nats per token.

A block of question q is read on the ruler built from the other question half. For each block: its thinking on the
system-prompt (d), thinker (r) and assistant (p) rulers, its answer on the assistant ruler (y), and its thinking length n.
Sources:
  own     the persona's own blocks, by condition: S = system-prompt cell, O = prefill-only cell, SP = system prompt +
          prefill cell, A = the system cell's thinking pasted with the system prompt removed and the answer re-sampled
          (think-swap arm A: one profiles file per system prompt index k, ref__A<k>__<role>)
  pairs   mixture and swap cells of two personas A and B, read on BOTH personas' rulers (dA, rA, pA, yA, dB, rB, pB, yB):
            mix  A's system prompt + B's opener, the model writes the thinking
            spo  A's system prompt + B's stored prefill-only thinking pasted, answer re-sampled
            ssp  A's system prompt + B's stored system-prompt + prefill thinking pasted, answer re-sampled
          a pair given by several runs is taken from the first run listed
  spn     a persona's system-prompt + prefill thinking pasted with no system prompt, answer re-sampled (more units for
          condition A); one or more folders of <kind>__none__<role> profiles, joined per role
  plain   per persona and question, the mean over the question's plain blocks (no system prompt, no opener) of d, r, p
          and y: the zero every coordinate is measured from in evidence_fit.py
Inputs: --profiles (2x2 cells and poles, pipeline/7_profiles.py), --rulers (rulers.py), --swap_a, --pairs RUN:ARM:DIR
(repeatable), --spn DIR (repeatable).
Output: <out>/evidence_coords.pkl {'own': {cond: {role: dict(q, v, n, d, r, p, y)}}, 'pairs': {(arm, A, B): dict(run, q,
v, n, dA, ..., yB)}, 'spn': {role: dict(q, v, n, d, r, p, y)}, 'plain': {role: dict(d, r, p, y)}} (arrays; float32 values).
Run (CPU): python experiments/persona_plane/coordinates.py --swap_a DIR --pairs v5:mix:DIR --pairs v5:spo:DIR ... --spn DIR
Next: evidence_fit.py."""
import os, sys, glob, pickle, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import logit_coords as C

COND = {'S': 'system', 'O': 'prefill_only', 'SP': 'system_prefill'}
f32 = lambda r: {k: (v.astype(np.float32) if isinstance(v, np.ndarray) and v.dtype.kind == 'f' else v) for k, v in r.items()}

def read(X, Dr):
    """d, r, p (thinking on rulers 0, 1, 2) and y (answer on ruler 2) of every block of X, other question half"""
    h = X['q'] % 2; rd = lambda sp, j: C.coord_h(X[sp], Dr, j, h)
    return dict(q=X['q'].astype(int), v=X['v'].astype(int), n=X['n_think'].astype(float), d=rd('think', 0), r=rd('think', 1), p=rd('think', 2), y=rd('answer', 2))

def own_role(args):
    r, profiles, rulers, swap_a, plain = args; Dr = C.load_rulers(rulers, r); out = {}
    for c, cell in COND.items():
        p = C.ref_path(profiles, cell, r)
        if p is not None: out[c] = f32(read(C.load(p), Dr))
    parts = [read(C.load(p), Dr) for k in range(5) for p in [f'{swap_a}/ref__A{k}__{r}.rollouts.npz'] if swap_a and os.path.exists(p)]
    if parts: out['A'] = f32({k: np.concatenate([x[k] for x in parts]) for k in parts[0]})
    PLN = C.load(plain); hp = PLN['q'] % 2
    base = {nm: C.per_question_mean(C.coord_h(PLN[sp], Dr, j, hp), PLN['q']) for nm, sp, j in (('d', 'think', 0), ('r', 'think', 1), ('p', 'think', 2), ('y', 'answer', 2))}
    return r, out, base

def pair(args):
    (arm, a, b), (run, p), rulers = args; X = C.load(p); r = dict(run=run)
    for tag, P in (('A', a), ('B', b)):
        x = read(X, C.load_rulers(rulers, P)); r.update(q=x['q'], v=x['v'], n=x['n'])
        for k in 'drpy': r[k + tag] = x[k]
    r = {k: r[k] for k in ('run', 'q', 'v', 'n', 'dA', 'rA', 'pA', 'yA', 'dB', 'rB', 'pB', 'yB')}
    return (arm, a, b), f32(r)

def spn_file(args):
    p, rulers = args; role = os.path.basename(p).split('__none__')[1][:-len('.rollouts.npz')]
    return role, f32(read(C.load(p), C.load_rulers(rulers, role)))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--rulers', default=os.path.join(C.OUT, 'rulers')); ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--swap_a', default='', help='profiles of think-swap arm A: ref__A<k>__<role>.rollouts.npz, k = 0..4')
    ap.add_argument('--pairs', action='append', default=[], help='RUN:ARM:DIR, ARM in mix, spo, ssp; DIR holds <prefix>__<A>__<B>.rollouts.npz')
    ap.add_argument('--spn', action='append', default=[], help='folder of <kind>__none__<role>.rollouts.npz')
    ap.add_argument('--np', type=int, default=12)
    A = ap.parse_args(); t0 = time.time(); os.makedirs(A.out, exist_ok=True)
    roles = sorted(f[:-4] for f in os.listdir(A.rulers) if f.endswith('.npy')); plain = C.pole_path(A.profiles, 'plain', rollouts=True)
    OUT = dict(own={c: {} for c in ('A', 'S', 'O', 'SP')}, pairs={}, spn={}, plain={})
    with Pool(A.np) as pool:
        for r, out, base in pool.imap(own_role, [(r, A.profiles, A.rulers, A.swap_a, plain) for r in roles]):
            for c in out: OUT['own'][c][r] = out[c]
            OUT['plain'][r] = base
        print(f'own blocks and plain zeros of {len(roles)} personas, {time.time() - t0:.0f}s', flush=True)
        cells = {}
        for spec in A.pairs:
            run, arm, d = spec.split(':', 2)
            for p in sorted(glob.glob(f'{d}/*.rollouts.npz')):
                a, b = os.path.basename(p)[:-len('.rollouts.npz')].split('__', 1)[1].split('__')
                if a != b and (arm, a, b) not in cells: cells[(arm, a, b)] = (run, p)
        for k, r in pool.imap(pair, [(k, v, A.rulers) for k, v in cells.items()], chunksize=2): OUT['pairs'][k] = r
        print(f'{len(cells)} pair cells, {time.time() - t0:.0f}s', flush=True)
        files = [p for d in A.spn for p in sorted(glob.glob(f'{d}/*__none__*.rollouts.npz'))]
        for role, r in pool.imap(spn_file, [(p, A.rulers) for p in files], chunksize=2):
            if role in OUT['spn']:
                assert not (set(zip(OUT['spn'][role]['q'].tolist(), OUT['spn'][role]['v'].tolist())) & set(zip(r['q'].tolist(), r['v'].tolist()))), role
                r = {k: np.concatenate([OUT['spn'][role][k], r[k]]) for k in r}
            OUT['spn'][role] = r
    pickle.dump(OUT, open(f'{A.out}/evidence_coords.pkl', 'wb'))
    print({c: sum(len(x['q']) for x in v.values()) for c, v in OUT['own'].items()}, 'own blocks;', len(OUT['pairs']), 'pair cells;', len(OUT['spn']), 'spn personas;', f'{time.time() - t0:.0f}s')
