#!/usr/bin/env python3
"""Figure 6: the thinking and the assistant persona spaces compared component by component (activations and log-prob).

Thinking personas come from the prefill_only cell (think span), answer personas from the system cell (answer span):
the cross pairing. 275 roles; only rollouts judged 3 on that span. K = 10 PCs per bank.

Activations, layer 32 (row 2 of the figure):
  thinking bank  the role vectors (pipeline/4_vectors.py) with the opener direction v (pipeline/6_opener_direction.py)
                 projected out, mean-centred, PCA
  answer bank    the role vectors, mean-centred, PCA
  row values     |cosine| between thinking PC k and answer PC k as directions
  axes           thinking axis = (matched neutral-opener pole - role mean), v projected out of both, unit length; the pole
                 is the mean think activation of default_prefilled over all its rollouts. Answer axis = 5_axis.py's
                 system/axis_answer.pt. Last cell = cosine between the two axes.
Log-probability (row 1):
  persona vector log(mean next-token profile over blocks judged 3), floor 1e-9, float64
  thinking bank  m = (persona centroid + neutral-opener pole `prefilled`) / 2, normalised; the two-arm log-prob opener
                 direction G (opener_logprob_direction.py) projected out of the persona vectors and the pole under
                 <a, b>_m; weighted PCA (SVD of the centred vectors times sqrt(m))
  answer bank    m = (persona centroid + sysdefault) / 2, weighted PCA, no removal
  loadings       on a PC: weighted cosine of the centred persona vector; on the axis (pole - persona mean): the expected
                 log-ratio sum_w Q_r(w) (d - mean)(w) of the persona's profile Q_r
  row values     |Spearman| over the 275 roles between their loadings on thinking PC k and answer PC k; last cell = the
                 Spearman of the two axes' loadings
Both rows also give each PC's share of the bank's variance. The greying threshold (role_order_null_95) comes from
ordering_nulls.py.

Inputs:  --run (2x2 outputs: role vectors, system/axis_answer.pt, the default_prefilled think archive or its layer file, see
         experiments/activation_rows.py), --opener
         (6_opener_direction.py), --profiles (7_profiles.py), --g (opener_logprob_direction.py), --nulls (ordering_nulls.py)
Output:  --out JSON in the layout of figure_data/order_think_answer/strip_values.json (figures/order_think_answer.py).
Run (CPU, from the repo root; torch to read the .pt files):  python experiments/persona_space/think_vs_answer.py
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_plane.logit_coords import load_sums, ref_path, pole_path, SPAN, MIN_BLOCKS, EPS, PROFILES
from experiments.persona_space.logprob_space import role_list

RUN = REPO / 'outputs/qwen3-32b/2x2'; L = 32; K = 10


def role_vectors(run, cond, span, roles, layer=L):
    """stored role vectors (4_vectors.py) at one layer, float64 [n_roles, hidden]"""
    import torch
    return np.stack([torch.load(Path(run) / cond / 'vectors' / span / f'{r}.pt', map_location='cpu', weights_only=False)['vector'][layer]
                     .float().numpy().astype(np.float64) for r in roles])


def spearman(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


# ---------------------------------------------------------------- activations
def pca(X, k=K):
    """mean-centred PCA -> components (k, hidden), cosine loadings (n, k), variance shares (k,)"""
    C = X - X.mean(0); U, S, Vt = np.linalg.svd(C, full_matrices=False)
    return Vt[:k], (C @ Vt[:k].T) / np.linalg.norm(C, axis=1, keepdims=True), (S ** 2 / (S ** 2).sum())[:k]


def activation_row(Xt, Xa, v, pole, axis_answer):
    """Xt, Xa: thinking / answer role vectors; v: unit opener direction; pole: neutral-opener thinking pole; all float64"""
    Xtp = Xt - np.outer(Xt @ v, v)
    Vt, _, share_t = pca(Xtp); Va, _, share_a = pca(Xa)
    ax_t = pole - (pole @ v) * v - Xtp.mean(0); ax_t /= np.linalg.norm(ax_t)
    ax_a = axis_answer / np.linalg.norm(axis_answer)
    return dict(direction_abs_cosine=[abs(float(Vt[k] @ Va[k])) for k in range(K)], axis_cosine=float(ax_t @ ax_a),
                variance_share_thinking=share_t.tolist(), variance_share_answer=share_a.tolist())


# ---------------------------------------------------------------- log-probability
def rated64(profiles, cond, role, span):
    """a persona's mean profile over its blocks judged 3 (dense sums, both halves), float64"""
    s, c = load_sums(ref_path(profiles, cond, role, rollouts=False)); si = SPAN[span]
    n = int(c[si][np.ix_([0], [0, 1])].sum()); assert n >= MIN_BLOCKS, (cond, role, n)
    return s[si][np.ix_([0], [0, 1])].sum((0, 1)).astype(np.float64) / n


def pole64(profiles, name, span):
    s, c = load_sums(pole_path(profiles, name)); si = SPAN[span]
    return s[si][np.ix_([2], [0, 1])].sum((0, 1)).astype(np.float64) / int(c[si][np.ix_([2], [0, 1])].sum())


def logprob_bank(Q, pp, G=None):
    """Q: persona profiles (n, V); pp: pole profile; G: direction to project out (thinking bank) or None.
    -> cosine loadings on PC1..K (n, K), axis loadings (n,), variance shares (K,)"""
    m = (Q.mean(0) + pp) / 2; m /= m.sum(); sq = np.sqrt(m)
    Lg = np.log(np.maximum(Q, EPS)); d = np.log(np.maximum(pp, EPS))
    if G is not None:
        gg = float((m * G * G).sum()); Lg = Lg - np.outer(((Lg * m) @ G) / gg, G); d = d - (float((m * d * G).sum()) / gg) * G
    mean = Lg.mean(0); C = (Lg - mean) * sq; U, S, Vt = np.linalg.svd(C, full_matrices=False)
    return (C @ Vt[:K].T) / np.linalg.norm(C, axis=1, keepdims=True), Q @ (d - mean), (S ** 2 / (S ** 2).sum())[:K]


def logprob_row(cos_t, ax_t, sh_t, cos_a, ax_a, sh_a):
    return dict(role_order_abs_spearman=[abs(spearman(cos_t[:, k], cos_a[:, k])) for k in range(K)], axis_spearman=spearman(ax_t, ax_a),
                variance_share_thinking=sh_t.tolist(), variance_share_answer=sh_a.tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=str(RUN))
    ap.add_argument('--opener', default=str(RUN / 'opener_direction.pt'))
    ap.add_argument('--terra_think', default=str(RUN / 'prefill_only/activations/think/default_prefilled.pt'))
    ap.add_argument('--profiles', default=PROFILES)
    ap.add_argument('--g', default=str(REPO / 'outputs/persona_space/opener_logprob_direction.npz'))
    ap.add_argument('--nulls', default=str(REPO / 'outputs/persona_space/ordering_nulls.json'))
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/strip_values.json'))
    a = ap.parse_args()
    import torch
    sys.path.insert(0, str(REPO / 'pipeline')); od = importlib.import_module('6_opener_direction')
    roles = role_list(a.roles)
    v = od.load_opener_direction(a.opener, L).double().numpy(); v /= np.linalg.norm(v)
    if Path(a.terra_think).exists():
        pole = od.mean_at_layer(od.load_think_archive(Path(a.terra_think)), L)
    else:   # the layer file of the Hugging Face dataset (experiments/activation_rows.py): the same rows, the same float32 mean
        from experiments.activation_rows import rows
        pole = torch.stack(list(rows(a.run, 'prefill_only', 'think', 'default_prefilled', L).values())).float().mean(0).double().numpy()
    axis_answer = torch.load(Path(a.run) / 'system/axis_answer.pt', map_location='cpu', weights_only=False)[L].float().numpy().astype(np.float64)
    act = activation_row(role_vectors(a.run, 'prefill_only', 'think', roles), role_vectors(a.run, 'system', 'answer', roles), v, pole, axis_answer)
    print('activations: direction |cos|', np.round(act['direction_abs_cosine'], 2).tolist(), 'axes', round(act['axis_cosine'], 3), flush=True)
    G = np.load(a.g)['g'].astype(np.float64)
    think = logprob_bank(np.stack([rated64(a.profiles, 'prefill_only', r, 'think') for r in roles]), pole64(a.profiles, 'prefilled', 'think'), G)
    answer = logprob_bank(np.stack([rated64(a.profiles, 'system', r, 'answer') for r in roles]), pole64(a.profiles, 'sysdefault', 'answer'))
    lp = logprob_row(*think, *answer)
    print('log-prob: role order |Spearman|', np.round(lp['role_order_abs_spearman'], 2).tolist(), 'axes', round(lp['axis_spearman'], 3), flush=True)
    out = dict(logprob=lp, activation=act, role_order_null_95=json.load(open(a.nulls)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, 'w'), indent=1); print('wrote', a.out)


if __name__ == '__main__':
    main()
