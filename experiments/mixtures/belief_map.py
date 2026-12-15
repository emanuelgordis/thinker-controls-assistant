#!/usr/bin/env python3
"""Map match between the personas' states and the personas' next-token distributions (appendix "Model belief and internal
representation": the belief_last_prompt and belief_through_cot figures and the numbers quoted with them).

Persona set: the 275 roles. A persona's parameters = its mean next-token distribution over the blocks of one span:
  --param system   the 2x2 system cell, blocks rated 3 (system-prompt thinking: rated 2 or 3)
  --param armA     think-swap arm A (system-cell thinking pasted with the prompt removed, answer re-sampled; swap_answers.py), all
                   blocks of all five system-prompt indices
estimated separately from even-question blocks (half A) and odd-question blocks (half B). Two coordinate systems: probability (the
distribution itself, centred on the persona mean) and log-odds (log of the distribution renormalised over word tokens, word tokens
only, weighted by sqrt(m), m = (mean persona distribution + the sysdefault pole) / 2 over word tokens).
A persona's state = its mean residual stream at one position, per question half (prompt_states.py or end_of_think_states.py; --pos
picks t_end = 0 or a_pre = 1 of the end-of-thinking files), centred on the persona mean.
Statistics (every cross-space number pairs half A of one space with half B of the other, both ways averaged):
  map match = linear CKA between the two persona configurations, every layer (and RSA, Spearman of pairwise distances); ceilings =
  the same statistic between a space's two halves; the prompt's bag of words (mean token embedding) in place of the state, if the
  state files carry it; the layer criterion = between-persona variance / mean within-persona scatter. At layer 32, the criterion's
  best layer and the layer of the best log-odds match: permuted-label nulls, held-out linear maps between the spaces (5-fold over
  personas, top-k PCs), and ridge decoding of the top 10 parameter PCs from the state (pc_decode_R2; the PC1 R^2 of 0.88-0.92 at the
  end of the thinking quoted in the text) against their split-half reliability. One seeded generator (0) runs through all of it in
  this order.
Per-persona parameter halves are cached in --out (params_halves_<param>_<span>_<filter>.npz).

In:  --states DIR (<role>.npz), --profiles (pipeline/7_profiles.py per-rollout files: ref__system__<role> for --param system,
     ref__A<k>__<role> for --param armA), --pole (the dense pole__sysdefault.npz of 7_profiles.py --poles)
Out: --out/map_match<tag>.json

The runs behind the figures (S = 2x2 states folder of prompt_states.py / end_of_think_states.py):
  --states S/prompt_side --span answer --tag _prompt_side                       last prompt token vs answers
  --states S/prompt_side --span think --tag _prompt_side_vs_think               ... vs system-prompt thinking
  --states S/end_of_think/SYS --pos 0 --tag _sys_tend_vs_answer                 last thinking token, with the prompt
  --states S/end_of_think/SYS --pos 1 --tag _sys_apre_vs_answer                 just before the answer, with the prompt
  --states S/end_of_think/ARMA --pos 1 --param armA --tag _arma_apre_vs_armAanswer_all     prompt removed, vs its own answers
  --states S/end_of_think/ARMA --pos 1 --tag _arma_apre_vs_sysanswer            prompt removed, vs the answers given with it

  python experiments/mixtures/belief_map.py --states outputs/mixtures/belief_map/prompt_side --span answer --tag _prompt_side \\
      --profiles outputs/qwen3-32b/2x2/profiles --pole outputs/qwen3-32b/2x2/profiles/pole__sysdefault.npz --out outputs/mixtures/belief_map
"""
import argparse, json, os, re, sys, numpy as np
from scipy.stats import spearmanr
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'experiments' / 'persona_plane'))
import logit_coords as C  # noqa: E402
EPS, V, NL, L0 = 1e-9, 151936, 64, 32; KS = (3, 10, 20, 50); NPERM = 500


def word_mask(tok):
    """Tokens that decode to a word piece: not markdown, whitespace or punctuation, and containing a letter."""
    toks = tok.batch_decode([[i] for i in range(V)]); W = np.zeros(V, bool)
    for i, s in enumerate(toks):
        md = (re.fullmatch(r'\s*[\*#\-\|>`_]+.*', s) and re.search(r'[\*#\|`]', s)) or s.strip() in ('-', '*', '**', '###', '##', '#', '|', '---')
        W[i] = not md and s.strip() != '' and not re.fullmatch(r'\W+', s.strip())
    return W & np.array([bool(re.search(r'[^\W\d_]', t)) for t in toks])


def prof_one(args):
    """per-persona mean profile over the span's blocks by question parity"""
    r, a = args
    rule = (lambda sc: sc >= 2) if (a.param == 'system' and a.span == 'think') else (lambda sc: sc == 3)
    if a.param == 'system':
        p = C.ref_path(a.profiles, 'system', r)
        if p is None: return r, None
        Xs = [C.load(p)]
    else:
        ps = [p for p in (C.ref_path(a.profiles, f'A{k}', r) for k in range(5)) if p]
        if not ps: return r, None
        Xs = [C.load(p) for p in ps]
    SA = SB = 0; nA = nB = 0
    for X in Xs:
        ok = X[f'{a.span}_has'] & (np.array([rule(s_) for s_ in X[f'score_{a.span}']]) if a.param == 'system' else X[f'{a.span}_has'])
        ha, hb = ok & (X['q'] % 2 == 0), ok & (X['q'] % 2 == 1)
        SA = SA + np.asarray(X[a.span][ha].sum(0)).ravel(); SB = SB + np.asarray(X[a.span][hb].sum(0)).ravel(); nA += int(ha.sum()); nB += int(hb.sum())
    if nA < 25 or nB < 25: return r, None
    return r, (SA / nA, SB / nB, nA, nB)


def param_halves(a):
    out = Path(a.out) / (f'params_halves_{a.param}_{a.span}_{"rated" if a.param == "system" else "all"}.npz')
    if not out.exists():
        roles_all = sorted(json.load(open(REPO / 'data/roles/role_list.json')))
        with ProcessPoolExecutor(a.procs) as ex: got = [(r, v) for r, v in ex.map(prof_one, [(r, a) for r in roles_all]) if v is not None]
        np.savez(out, roles=np.array([r for r, _ in got]), QA=np.stack([v[0] for _, v in got]).astype(np.float32), QB=np.stack([v[1] for _, v in got]).astype(np.float32),
                 nA=[v[2] for _, v in got], nB=[v[3] for _, v in got])
    return np.load(out)


def gram(X): X = X - X.mean(0); K = X @ X.T; Hn = np.eye(len(K)) - 1 / len(K); return Hn @ K @ Hn
def cka(K1, K2): return float((K1 * K2).sum() / np.sqrt((K1 * K1).sum() * (K2 * K2).sum()))
def dist(K): d = np.diag(K); return np.sqrt(np.maximum(d[:, None] + d[None] - 2 * K, 0))[np.triu_indices(len(K), 1)]
def rsa(K1, K2): return float(spearmanr(dist(K1), dist(K2)).correlation)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--states', required=True); ap.add_argument('--pos', type=int, default=1, help='end-of-thinking files: 0 = t_end, 1 = a_pre')
    ap.add_argument('--span', default='answer', choices=['answer', 'think']); ap.add_argument('--param', default='system', choices=['system', 'armA'])
    ap.add_argument('--profiles', required=True); ap.add_argument('--pole', required=True)
    ap.add_argument('--tag', default=''); ap.add_argument('--out', default=str(REPO / 'outputs/mixtures/belief_map')); ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    Zp = param_halves(a); roles = [r for r in Zp['roles'] if os.path.exists(f'{a.states}/{r}.npz')]; ix = [list(Zp['roles']).index(r) for r in roles]
    QA, QB = Zp['QA'][ix].astype(np.float64), Zp['QB'][ix].astype(np.float64)
    QA /= QA.sum(1, keepdims=True); QB /= QB.sum(1, keepdims=True); n = len(roles); print(n, 'personas with both halves in both spaces')
    from transformers import AutoTokenizer
    M = word_mask(AutoTokenizer.from_pretrained('Qwen/Qwen3-32B'))
    zp = np.load(a.pole); SI = 0 if a.span == 'think' else 1; pole = zp['sums'][SI, 2].sum(0).astype(np.float64) / zp['counts'][SI, 2].sum()
    rest = lambda P: (lambda x: x / x.sum(-1, keepdims=True))(P * M); m = (rest((QA + QB) / 2).mean(0) + rest(pole)) / 2; m /= m.sum(); sq = np.sqrt(m)
    logc = lambda Q: np.log(rest(Q) + EPS) * M
    PAR = {'probability': (QA - (QA + QB).mean(0) / 2, QB - (QA + QB).mean(0) / 2),
           'log-odds': ((lambda x, y: ((x - (x + y).mean(0) / 2) * sq, (y - (x + y).mean(0) / 2) * sq))(logc(QA), logc(QB)))}
    ZA = [np.load(f'{a.states}/{r}.npz') for r in roles]; sel = (lambda x: x[:, a.pos] if x.ndim == 3 else x); selw = (lambda w: w[:, a.pos] if w.ndim == 2 else w)
    A_ = np.stack([sel(z['meanA']) for z in ZA]); B_ = np.stack([sel(z['meanB']) for z in ZA]); W_ = np.stack([selw(z['within']) for z in ZA]); MU = np.stack([sel(z['mean']) for z in ZA])
    BOW = (np.stack([z['bowA'] for z in ZA]), np.stack([z['bowB'] for z in ZA])) if 'bowA' in ZA[0].files else None; A_ = A_ - MU.mean(0); B_ = B_ - MU.mean(0)
    crit = MU.var(0).sum(-1) / W_.mean(0)

    def perm_null(K1, K2, f, nperm=NPERM):
        out = []
        for _ in range(nperm): p = rng.permutation(len(K1)); out.append(f(K1, K2[np.ix_(p, p)]))
        return float(np.mean(out)), float(np.percentile(out, 97.5))
    def folds(nn, k=5): p = rng.permutation(nn); return [p[i::k] for i in range(k)]
    def heldout_map(Xsrc, Ytgt, k):
        """top-k PCs of the source, fit on the training personas, OLS to the target; pooled R^2 over held-out personas."""
        ss_res = ss_tot = 0.0
        for te in folds(len(Xsrc)):
            tr = np.setdiff1d(np.arange(len(Xsrc)), te); mu_x, mu_y = Xsrc[tr].mean(0), Ytgt[tr].mean(0); U, s, Vt = np.linalg.svd(Xsrc[tr] - mu_x, full_matrices=False)
            Ztr = (Xsrc[tr] - mu_x) @ Vt[:k].T; Zte = (Xsrc[te] - mu_x) @ Vt[:k].T; Wm = np.linalg.lstsq(np.c_[Ztr, np.ones(len(tr))], Ytgt[tr] - mu_y, rcond=None)[0]
            pred = np.c_[Zte, np.ones(len(te))] @ Wm + mu_y; ss_res += ((Ytgt[te] - pred) ** 2).sum(); ss_tot += ((Ytgt[te] - mu_y) ** 2).sum()
        return float(1 - ss_res / ss_tot)
    def ridge_cv(X, y):
        """ridge from X (n x d) to y (n,), 5-fold over personas, alpha by inner 5-fold on a grid; held-out R^2."""
        grid = np.logspace(-3, 3, 13) * np.trace(X @ X.T) / len(X); ss_res = ss_tot = 0.0
        def fit_pred(Xtr, ytr, Xte, al): K = Xtr @ Xtr.T; c = np.linalg.solve(K + al * np.eye(len(K)), ytr - ytr.mean()); return Xte @ (Xtr.T @ c) + ytr.mean()
        for te in folds(len(X)):
            tr = np.setdiff1d(np.arange(len(X)), te); mu = X[tr].mean(0); Xtr, Xte = X[tr] - mu, X[te] - mu; best, bs = None, np.inf
            for al in grid:
                e = 0.0
                for ite in folds(len(tr)):
                    itr = np.setdiff1d(np.arange(len(tr)), ite); e += ((y[tr][ite] - fit_pred(Xtr[itr], y[tr][itr], Xtr[ite], al)) ** 2).sum()
                if e < bs: bs, best = e, al
            pred = fit_pred(Xtr, y[tr], Xte, best); ss_res += ((y[te] - pred) ** 2).sum(); ss_tot += ((y[te] - y[tr].mean()) ** 2).sum()
        return float(1 - ss_res / ss_tot)

    res = dict(n_personas=n, layer_criterion=[float(x) for x in crit], best_layer=int(np.argmax(crit)))
    KP = {k: (gram(x), gram(y)) for k, (x, y) in PAR.items()}; KA = [(gram(A_[:, l]), gram(B_[:, l])) for l in range(NL)]
    res['layers'] = {}
    for k in PAR:
        pa, pb = KP[k]
        res['layers'][k] = dict(cka_cross=[0.5 * (cka(KA[l][0], pb) + cka(KA[l][1], pa)) for l in range(NL)], rsa_cross=[0.5 * (rsa(KA[l][0], pb) + rsa(KA[l][1], pa)) for l in range(NL)],
                                cka_param_ceiling=cka(pa, pb), rsa_param_ceiling=rsa(pa, pb))
    res['layers']['cka_act_ceiling'] = [cka(*KA[l]) for l in range(NL)]; res['layers']['rsa_act_ceiling'] = [rsa(*KA[l]) for l in range(NL)]
    if BOW is not None:
        KB = (gram(BOW[0]), gram(BOW[1]))
        res['bow'] = {k: dict(cka_vs_params=0.5 * (cka(KB[0], KP[k][1]) + cka(KB[1], KP[k][0])), rsa_vs_params=0.5 * (rsa(KB[0], KP[k][1]) + rsa(KB[1], KP[k][0]))) for k in PAR}
        res['bow']['cka_vs_act_by_layer'] = [0.5 * (cka(KB[0], KA[l][1]) + cka(KB[1], KA[l][0])) for l in range(NL)]; res['bow']['ceiling_cka'] = cka(*KB)
    print('layer criterion peaks at', res['best_layer'], '; map match by layer (probability):', np.round(res['layers']['probability']['cka_cross'][::8], 2), flush=True)
    LAYERS = sorted({L0, res['best_layer'], int(np.argmax(res['layers']['log-odds']['cka_cross']))}); res['detail'] = {}
    for l in LAYERS:
        XA, XB = A_[:, l].astype(np.float64), B_[:, l].astype(np.float64); d = dict(act_ceiling=dict(cka=cka(*KA[l]), rsa=rsa(*KA[l]), map_R2={str(k): heldout_map(XA, XB, k) for k in KS}))
        for k, (pa_, pb_) in PAR.items():
            pa, pb = KP[k]; e = dict(cka=0.5 * (cka(KA[l][0], pb) + cka(KA[l][1], pa)), rsa=0.5 * (rsa(KA[l][0], pb) + rsa(KA[l][1], pa)), param_ceiling=dict(cka=cka(pa, pb), rsa=rsa(pa, pb), map_R2={str(kk): heldout_map(pa_, pb_, kk) for kk in KS}))
            e['cka_null'], e['rsa_null'] = perm_null(KA[l][0], pb, cka), perm_null(KA[l][0], pb, rsa, 200)
            e['map_param_to_act_R2'] = {str(kk): 0.5 * (heldout_map(pa_, XB, kk) + heldout_map(pb_, XA, kk)) for kk in KS}; e['map_act_to_param_R2'] = {str(kk): 0.5 * (heldout_map(XA, pb_, kk) + heldout_map(XB, pa_, kk)) for kk in KS}
            Pp = (pa_ + pb_) / 2; U, s, Vt = np.linalg.svd(Pp - Pp.mean(0), full_matrices=False); ca, cb = (pa_ - Pp.mean(0)) @ Vt[:10].T, (pb_ - Pp.mean(0)) @ Vt[:10].T
            e['pc_variance_share'] = [float(x) for x in (s[:10] ** 2 / (s ** 2).sum())]; e['pc_reliability_r2'] = [float(np.corrcoef(ca[:, j], cb[:, j])[0, 1] ** 2) for j in range(10)]
            e['pc_decode_R2'] = [0.5 * (ridge_cv(XA, cb[:, j]) + ridge_cv(XB, ca[:, j])) for j in range(10)]; e['pc_decode_null_R2'] = [ridge_cv(XA, cb[rng.permutation(n), j]) for j in range(3)]
            d[k] = e; print(f"L{l} {k}: map match {e['cka']:.3f} (ceilings {d['act_ceiling']['cka']:.3f} / {e['param_ceiling']['cka']:.3f}, null {e['cka_null'][0]:.3f}); PC decode R2 {np.round(e['pc_decode_R2'][:3], 3)}", flush=True)
        res['detail'][str(l)] = d
    json.dump(res, open(Path(a.out) / f'map_match{a.tag}.json', 'w'), indent=1); print('wrote', Path(a.out) / f'map_match{a.tag}.json')


if __name__ == '__main__':
    main()
