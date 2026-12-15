"""Figure 10's strip: where every think block of the system-prompt and prefill-only cells sits between the system-prompt
and thinker coordinates, with the revenant block and the pirate block of the figure marked.

A block's position = thinker coordinate - system-prompt coordinate (e_in - e_about, nats per token), read on its own
persona's rated rulers before the neutral opener's push is removed (rulers.py, rulers_raw/; a block of question q on the
other question half's ruler). All blocks of the 275 personas with both coordinates finite, rated or not.
Marked blocks: the revenant's system-prompt block of question 133, prompt 3, and the pirate's prefill-only block of
question 31, prompt 3.
Inputs: --profiles (pipeline/7_profiles.py, system and prefill_only cells), --rulers (rulers.py rulers_raw/).
Output: <out>/style_strip.json: the two marked positions, the medians and counts of both cells, the revenant's
percentiles, and both cells' histograms (density per nat, bins of 0.05 over the 0.1-99.9% range rounded out to 0.5),
which the strip of figures/html/revenant_pirate_style.html draws.
Run (CPU): python experiments/persona_plane/style_strip.py [--profiles DIR] [--rulers DIR]"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from multiprocessing import Pool
import logit_coords as C

MARK = {'revenant': ('system', 'revenant', 133, 3), 'pirate': ('prefill_only', 'pirate', 31, 3)}

def one(a):
    profiles, rulers, r = a; Dr = C.load_rulers(rulers, r); out = {}
    for cell in ('system', 'prefill_only'):
        X = C.load(C.ref_path(profiles, cell, r)); h = X['q'] % 2
        ea, ei = C.coord_h(X['think'], Dr, 0, h).astype(np.float64), C.coord_h(X['think'], Dr, 1, h).astype(np.float64)
        out[cell] = dict(q=X['q'], v=X['v'], style=ei - ea, ok=np.isfinite(ei) & np.isfinite(ea))
    return r, out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--rulers', default=os.path.join(C.OUT, 'rulers_raw')); ap.add_argument('--out', default=C.OUT); ap.add_argument('--np', type=int, default=8)
    A = ap.parse_args(); roles = sorted(f[:-4] for f in os.listdir(A.rulers) if f.endswith('.npy'))
    with Pool(A.np) as pool: R = dict(pool.imap(one, [(A.profiles, A.rulers, r) for r in roles]))
    val = {c: np.concatenate([R[r][c]['style'][R[r][c]['ok']] for r in roles]) for c in ('system', 'prefill_only')}
    def pick(cell, role, q, v):
        x = R[role][cell]; i = np.flatnonzero((x['q'] == q) & (x['v'] == v)); assert len(i) == 1; return float(x['style'][i[0]])
    mk = {k: pick(*m) for k, m in MARK.items()}; rev_sys = R['revenant']['system']['style'][R['revenant']['system']['ok']]
    sysv, opv = val['system'], val['prefill_only']
    LO = float(np.floor(min(np.quantile(sysv, 0.001), np.quantile(opv, 0.001)) * 2) / 2); HI = float(np.ceil(max(np.quantile(sysv, 0.999), np.quantile(opv, 0.999)) * 2) / 2)
    edges = np.linspace(LO, HI, int(round((HI - LO) / 0.05)) + 1); dens = lambda v: (np.histogram(v, bins=edges)[0] / (len(v) * (edges[1] - edges[0]))).tolist()
    out = dict(marked=mk, median=dict(system=float(np.median(sysv)), prefill_only=float(np.median(opv)), revenant_system=float(np.median(rev_sys))),
               n=dict(system=len(sysv), prefill_only=len(opv), revenant_system=len(rev_sys)),
               revenant_percentile=dict(system=100 * float(np.mean(sysv < mk['revenant'])), prefill_only=100 * float(np.mean(opv < mk['revenant'])), revenant_system=100 * float(np.mean(rev_sys < mk['revenant']))),
               histogram=dict(edges=edges.tolist(), system=dens(sysv), prefill_only=dens(opv)))
    os.makedirs(A.out, exist_ok=True); json.dump(out, open(f'{A.out}/style_strip.json', 'w'), indent=1)
    print({k: round(v, 3) for k, v in mk.items()}, {k: round(v, 3) for k, v in out['median'].items()}, out['n'], 'axis', LO, HI)
