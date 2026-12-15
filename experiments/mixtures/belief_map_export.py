#!/usr/bin/env python3
"""Write the figure files of the belief-map figures from belief_map.py's outputs and the states.

  figure_data/belief_last_prompt/map_match.json   map match by layer at the last prompt token against the answers' map and the
      system-prompt thinking's map (probability coordinates), the prompt's bag of words against each, and the answers' split-half ceiling
  figure_data/belief_last_prompt/pc1_prediction.json   answer-map PC1 per persona, measured and predicted from the layer-46 last-prompt
      state by ridge (5-fold over personas, alpha by inner 5-fold CV; each half's state predicts the other half's PC1, averaged; seeded
      generator 0), and its held-out R^2; PC1's sign is set so that its larger end is positive
  figure_data/belief_through_cot/map_match.json   at layer 47, the map match with the answers that follow, with the system prompt
      (last prompt token, last thinking token, just before the answer) and with it removed (0 at the last prompt token, where every
      persona has the same state; the last thinking token and just before the answer against arm A's own answers); the prompt-removed
      state just before the answer against the answers given with the prompt; the thinking's own map against the answers' map
      (cross-half CKA of the two parameter maps: "the thinking's words alone")
The prompt-removed last-thinking-token value is computed here (float64 states, arm A's answers, all blocks).

In:  --maps (belief_map.py's --out: map_match_<tag>.json for the six runs listed there, params_halves_*.npz), --states (the folder
     holding prompt_side/ and end_of_think/ARMA/)
Out: --out/belief_last_prompt/, --out/belief_through_cot/

  python experiments/mixtures/belief_map_export.py --maps outputs/mixtures/belief_map --states outputs/mixtures/belief_map/states --out figure_data
"""
import argparse, json, os, numpy as np
from pathlib import Path
L_LAST, L_COT = 46, 47


def gram(X): X = X - X.mean(0); K = X @ X.T; Hn = np.eye(len(K)) - 1 / len(K); return Hn @ K @ Hn
def cka(K1, K2): return float((K1 * K2).sum() / np.sqrt((K1 * K1).sum() * (K2 * K2).sum()))


def halves(Z, ix):
    QA, QB = Z['QA'][ix].astype(np.float64), Z['QB'][ix].astype(np.float64); QA /= QA.sum(1, keepdims=True); QB /= QB.sum(1, keepdims=True); return QA, QB


def pc1_prediction(Zq, states):
    rng = np.random.default_rng(0)
    rq = [r for r in Zq['roles'] if os.path.exists(f'{states}/prompt_side/{r}.npz')]; PA, PB = halves(Zq, [list(Zq['roles']).index(r) for r in rq])
    Pp = (PA + PB) / 2; U, s, Vt = np.linalg.svd(Pp - Pp.mean(0), full_matrices=False)
    ca, cb, cm = ((X - Pp.mean(0)) @ Vt[:2].T for X in (PA, PB, Pp)); ca, cb, cm = ca[:, 0], cb[:, 0], cm[:, 0]; del PA, PB, Pp   # projected on the top two PCs, as the paper's run did; PC1 kept
    Zs = [np.load(f'{states}/prompt_side/{r}.npz') for r in rq]
    XA = np.stack([z['meanA'][L_LAST] for z in Zs]).astype(np.float64); XB = np.stack([z['meanB'][L_LAST] for z in Zs]).astype(np.float64)
    def folds(n, k=5): p = rng.permutation(n); return [p[i::k] for i in range(k)]
    def ridge_pred(X, y):
        grid = np.logspace(-3, 3, 13) * np.trace(X @ X.T) / len(X); pred = np.zeros(len(y))
        fit = lambda Xtr, ytr, Xte, a: Xte @ (Xtr.T @ np.linalg.solve(Xtr @ Xtr.T + a * np.eye(len(Xtr)), ytr - ytr.mean())) + ytr.mean()
        for te in folds(len(X)):
            tr = np.setdiff1d(np.arange(len(X)), te); m_ = X[tr].mean(0); Xtr, Xte = X[tr] - m_, X[te] - m_; best, bs = None, np.inf
            for a in grid:
                e = sum(((y[tr][ite] - fit(Xtr[np.setdiff1d(np.arange(len(tr)), ite)], y[tr][np.setdiff1d(np.arange(len(tr)), ite)], Xtr[ite], a)) ** 2).sum() for ite in folds(len(tr)))
                if e < bs: bs, best = e, a
            pred[te] = fit(Xtr, y[tr], Xte, best)
        return pred
    pred = 0.5 * (ridge_pred(XA, cb) + ridge_pred(XB, ca))
    r2 = 1 - ((cm - pred) ** 2).sum() / ((cm - cm.mean()) ** 2).sum()
    sgn = np.sign(cm.max() + cm.min()) or 1.0
    return dict(layer=L_LAST, roles=[str(r) for r in rq], pc1_measured=(cm * sgn).tolist(), pc1_predicted=(pred * sgn).tolist(), r2=float(r2))


def arma_last_thinking(Zp, states):
    """map match at L_COT of the prompt-removed last-thinking-token state with arm A's answers (all blocks), float64 states"""
    roles = [r for r in Zp['roles'] if os.path.exists(f'{states}/end_of_think/ARMA/{r}.npz')]; QA, QB = halves(Zp, [list(Zp['roles']).index(r) for r in roles])
    mu = (QA + QB).mean(0) / 2; KPA, KPB = gram(QA - mu), gram(QB - mu); del QA, QB
    Z = [np.load(f'{states}/end_of_think/ARMA/{r}.npz') for r in roles]
    A_ = np.stack([z['meanA'][:, 0] for z in Z]).astype(np.float64); B_ = np.stack([z['meanB'][:, 0] for z in Z]).astype(np.float64); MU = np.stack([z['mean'][:, 0] for z in Z]).astype(np.float64)
    A_ -= MU.mean(0); B_ -= MU.mean(0)
    return 0.5 * (cka(gram(A_[:, L_COT]), KPB) + cka(gram(B_[:, L_COT]), KPA))


def param_maps(X, Y):
    """cross-half CKA between two parameter maps (probability coordinates) over the personas in both"""
    rx, ry = list(X['roles']), list(Y['roles']); roles = [r for r in rx if r in ry]
    def prep(Z, rr):
        QA, QB = halves(Z, [rr.index(r) for r in roles]); mu = (QA + QB).mean(0) / 2; return QA - mu, QB - mu
    xa, xb = prep(X, rx); ya, yb = prep(Y, ry)
    return 0.5 * (cka(gram(xa), gram(yb)) + cka(gram(xb), gram(ya)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--maps', required=True); ap.add_argument('--states', required=True); ap.add_argument('--out', required=True)
    a = ap.parse_args(); M = Path(a.maps)
    J = lambda tag: json.load(open(M / f'map_match{tag}.json'))
    c = lambda j: j['layers']['probability']['cka_cross']
    ps, pst = J('_prompt_side'), J('_prompt_side_vs_think')
    sys_ans, sys_think, arma_ans = (np.load(M / f'params_halves_{x}.npz') for x in ('system_answer_rated', 'system_think_rated', 'armA_answer_all'))
    o = Path(a.out) / 'belief_last_prompt'; o.mkdir(parents=True, exist_ok=True)
    json.dump(dict(map_match_answers=c(ps), map_match_thinking=c(pst), words_answers=ps['bow']['probability']['cka_vs_params'],
                   words_thinking=pst['bow']['probability']['cka_vs_params'], split_half_ceiling=ps['layers']['probability']['cka_param_ceiling']),
              open(o / 'map_match.json', 'w'), indent=1)
    json.dump(pc1_prediction(sys_ans, a.states), open(o / 'pc1_prediction.json', 'w'), separators=(',', ':'))
    st, sa, aa_own, aa_sys = J('_sys_tend_vs_answer'), J('_sys_apre_vs_answer'), J('_arma_apre_vs_armAanswer_all'), J('_arma_apre_vs_sysanswer')
    o = Path(a.out) / 'belief_through_cot'; o.mkdir(parents=True, exist_ok=True)
    json.dump(dict(layer=L_COT, with_prompt=[c(ps)[L_COT], c(st)[L_COT], c(sa)[L_COT]], without_prompt=[0.0, arma_last_thinking(arma_ans, a.states), c(aa_own)[L_COT]],
                   without_vs_answers_with_prompt=c(aa_sys)[L_COT], thinking_words_alone=param_maps(sys_think, sys_ans)),
              open(o / 'map_match.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
