"""Figure 9: do personas line up the same way in activations and in log-probabilities?

Banks (275 personas; the default is never in a fit):
  activations, prefill think / system answer   4_vectors.py role vectors at layer 32 (prefill_only/think, system/answer),
                                               PCA after centring on the persona mean
  log-prob, prefill think / system answer      log of each persona's rated mean profile (blocks judged 3, dense sums;
                                               floor 1e-9), PCA weighted by m = (persona centroid + pole) / 2 (poles plain
                                               and sysdefault): SVD of the centred log vectors x sqrt(m)
  AA released                                  Lu et al.'s released Qwen3-32B role vectors at layer 32 (one per role)
A persona's loading on a PC = cosine of its centred vector with the PC (weighted cosine in log space); each PC is signed
toward its bank's default. Ordering agreement = Spearman correlation of loadings over the 275 personas.
  - Figure 9 bars: same-index PCs, activations vs log-prob, system answer (within_ours); variance share of each PC.
  - Grey threshold: for each of our four banks against AA's, the 95th percentile of the largest |rho| in the 10 x 10 PC
    grid under a persona-label permutation (2,000 permutations); the figure uses the largest of the four. The agreement
    loop also bootstraps a CI for each same-index and best-matching PC pair (2,000 draws, personas resampled); it is kept
    because it shares the random stream that the permutations of later banks draw from.
  - Assistant axis: persona coordinates on the activation axis vs on the log-prob axis (logprob_axis.py RESULTS.json,
    family system/answer/sysdefault), Spearman rho with a 95% bootstrap CI (2,000 resamples of personas).
Inputs: --profiles (pipeline/7_profiles.py), --run (2x2 run folder: <cell>/vectors/<span>/<role>.pt), --aa (Lu et al.'s
released vectors for qwen-3-32b: role_vectors/<role>.pt and default_vector.pt, from the Hugging Face dataset
lu-christina/assistant-axis-vectors), --axis_results (logprob_axis.py RESULTS.json, made with --run).
Outputs in --out: ORDERING.json (all of the above) and ordering.json (the numbers Figure 9 draws; the paper's copy is
figure_data/order_act_logprob/ordering.json).
Run (CPU, torch): python experiments/persona_plane/ordering.py --run DIR --aa DIR [--profiles DIR] [--axis_results F]"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from scipy.stats import rankdata, spearmanr
import logit_coords as C

L = 32; K = 10; EPS = 1e-9; MIN = 50

def act_pca(X, de=None):
    mean = X.mean(0); Cc = X - mean; U, S, Vt = np.linalg.svd(Cc, full_matrices=False); comps = Vt[:K].copy()
    if de is not None:
        for k in range(K):
            if (de - mean) @ comps[k] < 0: comps[k] = -comps[k]
    score = Cc @ comps.T; cos = score / np.linalg.norm(Cc, axis=1, keepdims=True)
    return dict(cos=cos, score=score, share=(S**2 / (S**2).sum())[:K], comps=comps, mean=mean)
def log_pca(Lg, m, de=None):
    sm = np.sqrt(m); mean = Lg.mean(0); Cc = (Lg - mean) * sm; U, S, Vt = np.linalg.svd(Cc, full_matrices=False); Vk = Vt[:K].copy()
    if de is not None:
        d = (de - mean) * sm
        for k in range(K):
            if d @ Vk[k] < 0: Vk[k] = -Vk[k]
    score = Cc @ Vk.T; cos = score / np.linalg.norm(Cc, axis=1, keepdims=True)
    return dict(cos=cos, score=score, share=(S**2 / (S**2).sum())[:K], comps=Vk, mean=mean)
def ranks(M): return np.apply_along_axis(rankdata, 0, M)
def rho_matrix(A, B):
    ra, rb = ranks(A), ranks(B); za = (ra - ra.mean(0)) / ra.std(0); zb = (rb - rb.mean(0)) / rb.std(0); return za.T @ zb / A.shape[0]

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--run', required=True); ap.add_argument('--aa', required=True)
    ap.add_argument('--axis_results', default=os.path.join(C.OUT, 'logprob_axis', 'RESULTS.json')); ap.add_argument('--out', default=C.OUT)
    A = ap.parse_args(); t0 = time.time(); os.makedirs(A.out, exist_ok=True)
    ROLES = C.roles_with(A.profiles, ('system',)); assert len(ROLES) == 275
    assert all(os.path.exists(f'{A.aa}/role_vectors/{r}.pt') for r in ROLES), 'role list differs from the released set'
    stored = lambda cond, span, r: torch.load(f'{A.run}/{cond}/vectors/{span}/{r}.pt', map_location='cpu', weights_only=False)['vector'][L].float().numpy().astype(np.float64)
    B = {}
    aa = np.stack([torch.load(f'{A.aa}/role_vectors/{r}.pt', map_location='cpu', weights_only=False)[L].float().numpy().astype(np.float64) for r in ROLES])
    aa_def = torch.load(f'{A.aa}/default_vector.pt', map_location='cpu', weights_only=False)[L].float().numpy().astype(np.float64)
    B['AA released'] = act_pca(aa, aa_def)
    for name, cond, span in (('activations, prefill think', 'prefill_only', 'think'), ('activations, system answer', 'system', 'answer')):
        B[name] = act_pca(np.stack([stored(cond, span, r) for r in ROLES]), stored(cond, span, 'default'))
    for name, cond, span, pole in (('log-prob, prefill think', 'prefill_only', 'think', 'plain'), ('log-prob, system answer', 'system', 'answer', 'sysdefault')):
        si = C.SPAN[span]; P = {}
        for r in ROLES:
            p, n = C.prof(*C.load_sums(C.ref_path(A.profiles, cond, r, rollouts=False)), si, [0], [0, 1]); assert n >= MIN, (r, n); P[r] = p
        pp = C.prof(*C.load_sums(C.pole_path(A.profiles, pole)), si, [2], [0, 1])[0]
        m = (np.mean([P[r] for r in ROLES], 0) + pp) / 2; m = (m / m.sum()).astype(np.float32)
        Lg = np.stack([np.log(np.maximum(P[r], EPS)).astype(np.float32) for r in ROLES]); de = np.log(np.maximum(pp, EPS)).astype(np.float32)
        B[name] = log_pca(Lg, m, de); print(name, f'{time.time() - t0:.0f}s', flush=True)
    # agreement of each of our banks with AA's (the permutation null of the grey threshold)
    OURS = [k for k in B if k != 'AA released']; Aa = B['AA released']; RES = {'K': K, 'layer': L, 'eps': EPS, 'roles': ROLES, 'share': {k: B[k]['share'].tolist() for k in B}, 'agreement': {}}
    rng = np.random.default_rng(20261106); NB = 2000; NP = 2000
    ra = ranks(Aa['cos']); za = (ra - ra.mean(0)) / ra.std(0)
    for k in OURS:
        M = rho_matrix(B[k]['cos'], Aa['cos'])
        zb = (lambda r: (r - r.mean(0)) / r.std(0))(ranks(B[k]['cos'])); mx = []; one = []
        for _ in range(NP):
            perm = rng.permutation(275); G = zb.T @ za[perm] / 275; mx.append(np.abs(G).max()); one.append(abs(G[0, 0]))
        same = []; best = []
        for j in range(K):
            for tag, i, out in (('same', j, same), ('best', int(np.abs(M[:, j]).argmax()), best)):
                sg = np.sign(M[i, j]); bs = []
                for _ in range(NB):
                    ix = rng.integers(275, size=275); bs.append(sg * spearmanr(B[k]['cos'][ix, i], Aa['cos'][ix, j])[0])
                out.append(dict(ours=i + 1, aa=j + 1, rho=float(M[i, j]), abs=float(abs(M[i, j])), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]))
        RES['agreement'][k] = dict(rho=M.tolist(), same=same, best=best, null_95_single=float(np.percentile(one, 95)), null_95_familywise=float(np.percentile(mx, 95)))
        print(k, 'vs AA: same-index |rho| PC1-5', [round(s['abs'], 3) for s in same[:5]], 'null', round(RES['agreement'][k]['null_95_familywise'], 3), f'{time.time() - t0:.0f}s', flush=True)
    RES['within_ours'] = {}
    for a_, b_ in (('activations, prefill think', 'log-prob, prefill think'), ('activations, system answer', 'log-prob, system answer'), ('activations, prefill think', 'activations, system answer'), ('log-prob, prefill think', 'log-prob, system answer')):
        RES['within_ours'][f'{a_} | {b_}'] = rho_matrix(B[a_]['cos'], B[b_]['cos']).tolist()
    # the assistant axis: activation vs log-prob persona coordinates
    F = json.load(open(A.axis_results))['families']['system/answer/sysdefault']; ac = F['act_coords']; ec = F['eps']['1e-09']['coord_elr']; rs = sorted(set(ac) & set(ec))
    a, b = np.array([ac[r] for r in rs]), np.array([ec[r] for r in rs]); Bi = np.random.default_rng(0).integers(0, 275, (10000, 275))
    rho = lambda x, y: float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])
    ci = [np.corrcoef(rankdata(a[i]), rankdata(b[i]))[0, 1] for i in Bi[:2000]]
    RES['assistant'] = dict(rho=rho(a, b), ci95=[float(np.percentile(ci, 2.5)), float(np.percentile(ci, 97.5))] if len(rs) == 275 else None, n=len(rs))
    json.dump(RES, open(f'{A.out}/ORDERING.json', 'w'), indent=1)
    an, lg = 'activations, system answer', 'log-prob, system answer'
    fig = dict(pc_rho_act_vs_logprob=[float(x) for x in np.diag(np.array(RES['within_ours'][f'{an} | {lg}']))[:10]], assistant_axis_rho=RES['assistant']['rho'],
               assistant_axis_rho_ci95=RES['assistant']['ci95'], n_personas=RES['assistant']['n'], variance_share=dict(activations=RES['share'][an][:10], logprob=RES['share'][lg][:10]),
               null_95_familywise=max(RES['agreement'][k]['null_95_familywise'] for k in RES['agreement']))
    json.dump(fig, open(f'{A.out}/ordering.json', 'w'), indent=1)
    print('assistant axis rho', round(RES['assistant']['rho'], 4), RES['assistant']['ci95'], '| same-index rho, system answers:', np.round(fig['pc_rho_act_vs_logprob'], 3).tolist(), f'| {time.time() - t0:.0f}s')
