"""Shared log-prob ("logit space") helpers: loading next-token profiles, rated references, log-ratio rulers, removing the
neutral opener's push, and nats-per-token coordinates. Imported by the scripts of this folder and of other experiments.

Objects (Qwen3-32B, V = 151,936 tokens; profiles from pipeline/7_profiles.py):
  profile Q        a block's mean next-token distribution over its span (think or answer). The per-rollout file keeps the
                   top tokens covering 99.5% of the mass (loaded here as a CSR matrix, one row per rollout, NOT renormalised).
  pole             the mean profile of all 1,200 blocks of a default: plain (no system prompt, no opener), prefilled (the
                   neutral opener, no system prompt), sysdefault (the default system prompt).
  rated reference  a persona's mean profile over its blocks judged in role (RULE below; at least MIN_BLOCKS blocks).
  ruler D          a clipped log-ratio of two mean profiles, D = clip(log(Q_a + 1e-9) - log(Q_b + 1e-9), -10, 10).
                   Four per persona and question half (index j of the ruler array):
                     0  system-prompt ruler  log Q(system-prompt thinking) - log Q(plain thinking)
                     1  thinker ruler        log Q(prefill thinking)       - log Q(neutral-opener thinking)
                     2  assistant ruler      log Q(system-prompt answers)  - log Q(plain answers)
                     3  prefill ruler        log Q(prefill answers)        - log Q(neutral-opener answers)
                   (the code calls their coordinates e_about, e_in, a_perf, a_persp.)
  coordinate       of a block on a ruler: sum_w q(w) D(w) / sum_w q(w), in nats per token: the expected log-ratio of the
                   block's own next-token distribution. A block of question q is always read on the ruler built from the
                   other question half (q % 2), so its own question never helps define the ruler.
  G_N              the neutral opener's own push on the thinking, clip(log Q(neutral-opener thinking) - log Q(plain
                   thinking)). project_out() removes it from the two thinking rulers under the weighted inner product
                   <a, b>_m = sum_w m(w) a(w) b(w), with m = (mean rated prefill-thinking profile + neutral-opener pole) / 2.
File layout (one profiles folder): ref__<condition>__<role>.npz / .rollouts.npz for the 2x2 cells and pole__<name>.npz /
.rollouts.npz for the poles, as written by pipeline/7_profiles.py.
"""
import os, json
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(_v, "1")
import numpy as np, scipy.sparse as sps

V = 151936; EPS, CLIP = 1e-9, 10.0
CELLS = ('system', 'prefill_only', 'system_prefill'); SPAN = {'think': 0, 'answer': 1}
RULERS = ('system_prompt', 'thinker', 'assistant', 'prefill')
# a block counts for a persona's rated reference if its span was judged: system-prompt thinking >= 2, everything else 3
RULE = {('system', 'think'): lambda s: s >= 2, ('prefill_only', 'think'): lambda s: s == 3,
        ('system', 'answer'): lambda s: s == 3, ('prefill_only', 'answer'): lambda s: s == 3}
MIN_BLOCKS = 50
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROFILES = os.path.join(REPO, 'outputs', 'qwen3-32b', '2x2', 'profiles')   # default profiles folder (7_profiles.py)
OUT = os.path.join(REPO, 'outputs', 'persona_plane')                         # default output folder of this experiment


# ---------- files
def ref_path(profiles, cell, role, rollouts=True):
    p = os.path.join(profiles, f'ref__{cell}__{role}' + ('.rollouts.npz' if rollouts else '.npz'))
    return p if os.path.exists(p) else None
def pole_path(profiles, name, rollouts=False):
    return os.path.join(profiles, f'pole__{name}' + ('.rollouts.npz' if rollouts else '.npz'))
def roles_with(profiles, cells=('system', 'prefill_only')):
    """roles that have per-rollout profiles in every one of `cells`"""
    pre = f'ref__{cells[0]}__'
    rs = sorted(f[len(pre):-len('.rollouts.npz')] for f in os.listdir(profiles) if f.startswith(pre) and f.endswith('.rollouts.npz'))
    return [r for r in rs if all(ref_path(profiles, c, r) for c in cells)]


# ---------- loaders
def load(p):
    """per-rollout file -> dict: q, v (question, prompt index), score_think / score_answer (-1 = unscored), n_think (thinking
    tokens), index, and for each span a CSR matrix (n, V) of the sparse profiles plus a mask '<span>_has' (span present)."""
    d = np.load(p); idx = json.loads(str(d['index'])); n = len(idx); out = dict(q=np.array([m['question_index'] for m in idx]), v=np.array([m['prompt_index'] for m in idx]))
    out['score_think'] = np.array([(-1 if m.get('score_think') is None else m['score_think']) for m in idx]); out['score_answer'] = np.array([(-1 if m.get('score_answer') is None else m['score_answer']) for m in idx])
    to = d['think_tok_off']; out['n_think'] = np.diff(to).astype(int); out['index'] = idx
    for sp in ('think', 'answer'):
        off = d[f'{sp}_prof_off'].astype(np.int64); out[sp] = sps.csr_matrix((d[f'{sp}_prof_vals'].astype(np.float32), d[f'{sp}_prof_ids'].astype(np.int64), off), shape=(n, V)); out[sp + '_has'] = np.diff(off) > 0
    return out
def load_sums(p):
    z = np.load(p); return z['sums'], z['counts']
def prof(sums, counts, span, groups, halves):
    """mean profile from dense sums over the given score groups (0 = judged 3, 1 = judged 0-2, 2 = unscored) and stored halves"""
    s = sums[span][np.ix_(groups, halves)].sum((0, 1)); n = int(counts[span][np.ix_(groups, halves)].sum())
    return (s / n if n else None), n
def pole(path, sp):
    """a pole's mean profile over all its blocks (dense file; poles are unscored, group 2), span index sp"""
    d = np.load(path); s = d['sums'].astype(np.float64); c = d['counts']; return s[sp][2].sum(0) / c[sp][2].sum()
def rated_profile(dense, rollouts, cell, sp):
    """a persona's rated mean profile for one span from its dense sums: blocks judged 3 (group 0, both halves); for system-prompt
    thinking (rule >= 2) the blocks judged 2 are added from the per-rollout file, each top-K profile renormalised to 1.
    -> (profile float32 or NaN, number of blocks, extra stats)"""
    d = np.load(dense); s = d['sums'].astype(np.float64); c = d['counts']; si = SPAN[sp]; out = {}
    tot = s[si][0].sum(0); n = int(c[si][0].sum())
    if cell == 'system' and sp == 'think':
        z = np.load(rollouts); idx = json.loads(str(z['index'])); off = z['think_prof_off'].astype(np.int64)
        st = np.array([(-1 if m['score_think'] is None else m['score_think']) for m in idx]); has = np.diff(off) > 0; m2 = (st == 2) & has
        ids, vals = z['think_prof_ids'].astype(np.int64), z['think_prof_vals'].astype(np.float64); cov = z['think_coverage'][m2]
        add = np.zeros(V)
        for i in np.flatnonzero(m2):
            seg = slice(off[i], off[i + 1]); vv = vals[seg]; add += np.bincount(ids[seg], vv / vv.sum(), minlength=V)
        tot = tot + add; n2 = int(m2.sum()); out['n_think_score2'] = n2; out['n_think_rated3'] = n; n += n2
        out['score2_coverage_mean'] = float(cov.mean()) if n2 else None; out['score2_coverage_min'] = float(cov.min()) if n2 else None; out['score2_mass_share'] = float(n2 / n)
    return ((tot / n).astype(np.float32) if n else np.full(V, np.nan, np.float32)), n, out


# ---------- rulers and coordinates
shift = lambda a, b, eps=EPS, clip=CLIP: np.clip(np.log(a + eps) - np.log(b + eps), -clip, clip).astype(np.float32)
def coord(Q, D):
    """rows of Q (CSR) on ruler D (dense, V) -> nats per token (NaN for an empty span)"""
    rs = np.asarray(Q.sum(1)).ravel(); return np.where(rs > 0, (Q @ D) / np.where(rs > 0, rs, 1), np.nan)
def coord_h(Q, Dr, j, h):
    """rows of question half h (= q % 2) read on ruler j of the OTHER half; Dr = (2 halves, 4 rulers, V)"""
    return np.where(h == 0, coord(Q, Dr[1, j]), coord(Q, Dr[0, j]))
def poles(profiles):
    """(QP, QN): plain and neutral-opener poles, each [think, answer]"""
    return [pole(pole_path(profiles, 'plain'), s) for s in (0, 1)], [pole(pole_path(profiles, 'prefilled'), s) for s in (0, 1)]
def rated_rulers(S, O, QP, QN):
    """a persona's four rulers per question half from its rated blocks. S, O = load() of its system-prompt and prefill-only
    cells; QP, QN = poles(). Each half's ruler is built from that half's questions (q % 2 == h); a ruler with fewer than
    MIN_BLOCKS qualifying blocks over both halves is NaN. -> (2, 4, V) float32, counts"""
    out = {}; counts = {}
    def qual(X, cell, sp): return X[sp + '_has'] & RULE[(cell, sp)](X['score_' + sp])
    for h in (0, 1):
        def cm(X, cell, sp):
            m = (X['q'] % 2 == h) & qual(X, cell, sp); counts[f'{cell}|{sp}|half{h}'] = int(m.sum()); return np.asarray(X[sp][m].sum(0)).ravel() / max(m.sum(), 1)
        out[h] = np.stack([shift(cm(S, 'system', 'think'), QP[0]), shift(cm(O, 'prefill_only', 'think'), QN[0]), shift(cm(S, 'system', 'answer'), QP[1]), shift(cm(O, 'prefill_only', 'answer'), QN[1])])
    for j, (cell, sp) in enumerate((('system', 'think'), ('prefill_only', 'think'), ('system', 'answer'), ('prefill_only', 'answer'))):
        tot = counts[f'{cell}|{sp}|half0'] + counts[f'{cell}|{sp}|half1']; counts[f'{cell}|{sp}|total'] = tot
        if tot < MIN_BLOCKS: out[0][j] = np.nan; out[1][j] = np.nan; counts[f'{cell}|{sp}|dropped'] = True
    return np.stack([out[0], out[1]]), counts
def opener_push_and_weight(profiles, roles):
    """G_N (float32, V) and the thinking-space weight m (float32, sums to 1; mean over roles of the rated prefill-thinking
    profile (blocks judged 3, roles with at least MIN_BLOCKS) plus the neutral-opener pole, halved). -> GN, m, roles used"""
    GN = shift(pole(pole_path(profiles, 'prefilled'), 0), pole(pole_path(profiles, 'plain'), 0))
    P = []
    for r in roles:
        p, n = prof(*load_sums(ref_path(profiles, 'prefill_only', r, rollouts=False)), 0, [0], [0, 1])
        if n >= MIN_BLOCKS: P.append(p)
    pp = prof(*load_sums(pole_path(profiles, 'prefilled')), 0, [2], [0, 1])[0]
    m = (np.mean(P, 0) + pp) / 2; m = (m / m.sum()).astype(np.float32)
    return GN.astype(np.float32), m, len(P)
def project_out(Dr, GN, M):
    """remove G_N from the two thinking rulers of Dr (2, 4, V) under <.,.>_m: D' = D - (<D,G_N>_m / <G_N,G_N>_m) G_N.
    -> (projected copy, {ruler|half: dict(share = weighted cos^2 with G_N, wcos)})"""
    out = Dr.copy(); sh = {}; gg = float((M * GN * GN).sum())
    for h in (0, 1):
        for j, nm in ((0, 'about'), (1, 'in')):
            d = Dr[h, j]
            if not np.isfinite(d).all(): sh[f'{nm}|h{h}'] = None; continue
            a = float((M * d * GN).sum()) / gg; dd = float((M * d * d).sum())
            out[h, j] = d - a * GN; sh[f'{nm}|h{h}'] = dict(share=a * a * gg / dd, wcos=a * np.sqrt(gg / dd))
    return out, sh
def planner_c(Dr, M):
    """per half, c = <D_sp, D_th>_m / <D_th, D_th>_m of the system-prompt ruler on the thinker ruler (float64), and their weighted
    cosine. The planner ruler is D_sp - c D_th, so a block's planner evidence = system-prompt evidence - c x thinker evidence."""
    M = M.astype(np.float64); D = Dr.astype(np.float64); c, w = [], []
    for h in (0, 1):
        d, t = D[h, 0], D[h, 1]; dt = float((M * d * t).sum()); tt = float((M * t * t).sum()); dd = float((M * d * d).sum())
        c.append(dt / tt); w.append(dt / np.sqrt(tt * dd))
    return dict(c=c, wcos=w)
def load_rulers(root, role):
    """stored rulers of a role (float16 on disk) -> float32 (2 halves, 4 rulers, V)"""
    return np.load(os.path.join(root, f'{role}.npy')).astype(np.float32)
def score_rows(X, Dr, role):
    """every block of X on the role's four rulers (other question half) -> list of dicts (role, q, v, e_about, e_in, a_perf,
    a_persp, n_think): thinking on the system-prompt and thinker rulers, the answer on the assistant and prefill rulers"""
    h = X['q'] % 2; res = {}
    for j, (sp, nm) in enumerate((('think', 'e_about'), ('think', 'e_in'), ('answer', 'a_perf'), ('answer', 'a_persp'))):
        res[nm] = coord_h(X[sp], Dr, j, h)
    return [dict(role=role, q=int(X['q'][i]), v=int(X['v'][i]), e_about=float(res['e_about'][i]), e_in=float(res['e_in'][i]), a_perf=float(res['a_perf'][i]),
                 a_persp=float(res['a_persp'][i]), n_think=int(X['n_think'][i])) for i in range(len(X['q']))]
def per_question_mean(c, q, nq=240):
    """mean of a coordinate over the blocks of each question (NaN where a question has none)"""
    m = np.isfinite(c); s = np.bincount(q[m], c[m], minlength=nq); n = np.bincount(q[m], minlength=nq); return np.where(n > 0, s / np.maximum(n, 1), np.nan)
