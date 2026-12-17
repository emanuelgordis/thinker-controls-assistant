"""Table 5 (tab:blind, blind identification): from one block, which of the 275 personas wrote it? Logits against activations.

Cells: prefill_only/think ("Prefill CoT"), system/think ("System-prompt CoT"), system/answer ("Assistant"), and
prefill_only/answer (computed, not in the table). Only rated blocks (judged 3; system-prompt thinking judged >= 2).
References = each persona's mean over its blocks of even questions; test = every block of an odd question; a persona needs
25 blocks in each half. A test block is ranked against all references of its own cell: top-1 / top-5 = how often its own
persona ranks first / in the first five.
  logits       references = the mean of the stored sparse profiles, restricted to whole-word tokens and renormalised;
               a block's score for a reference = the expected log-probability of its own (word-token) profile under the
               reference, sum_w q(w) log Q_ref(w) / sum_w q(w); nearest = the highest score.
  activations  the layer-32 span means of pipeline/2_activations.py; in prefill_only/think the opener direction is
               projected out; nearest = Euclidean distance after centring on the reference mean.
Whole-word tokens: the decoded token is not markdown, whitespace or punctuation (word_categories), has a letter, and is
a run of ASCII letters that starts with a space or a capital letter, minus contraction stems (isn, doesn, ...).
Inputs: --profiles (pipeline/7_profiles.py per-rollout files with scores), --run (2x2 run folder: <cell>/activations/
<span>/<role>.pt or the layer-32 files of experiments/activation_rows.py, and <cell>/scores/<span>/<role>.json), --opener (vectors/qwen3-32b/directions_L32.pt, key
vectors.opener), the Qwen3-32B tokenizer.
Output: <out>/blind_id.json {cell/span: {logits: {top1, top5, n_blocks, n_personas}, activations: {...}}}.
Run (CPU; transformers, torch; reads every role's activations): python experiments/persona_plane/blind_id.py --run DIR"""
import os, sys, re, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import logit_coords as C

EPS, V, L = 1e-9, 151936, 32
CELLS = [('prefill_only', 'think'), ('system', 'think'), ('system', 'answer'), ('prefill_only', 'answer')]
RULE = lambda cell, span, s: (s >= 2) if (cell, span) == ('system', 'think') else (s == 3)
STEMS = {'isn', 'doesn', 'didn', 'wasn', 'weren', 'aren', 'couldn', 'wouldn', 'shouldn', 'hasn', 'haven', 'hadn', 'won', 'ain', 'the', 'don'}

def word_categories(toks):
    """per token: 0 word, 1 markdown, 2 whitespace, 3 punctuation (regex on the decoded token)"""
    cat = np.zeros(len(toks), np.int8)
    for i, s in enumerate(toks):
        if (re.fullmatch(r'\s*[\*#\-\|>`_]+.*', s) and re.search(r'[\*#\|`]', s)) or s.strip() in ('-', '*', '**', '###', '##', '#', '|', '---'): cat[i] = 1
        elif s.strip() == '': cat[i] = 2
        elif re.fullmatch(r'\W+', s.strip()): cat[i] = 3
    return cat

def word_tokens(toks):
    M = (word_categories(toks) == 0) & np.array([bool(re.search(r'[^\W\d_]', t)) for t in toks])
    is_word = lambda t: bool(re.fullmatch(r' ?[A-Za-z]+', t)) and (t.startswith(' ') or t[:1].isupper()) and t.strip().lower() not in STEMS
    return (M & np.array([is_word(t) for t in toks])).astype(np.float32)

def act_one(a):
    import torch
    from activation_rows import rows
    run, cell, span, r = a; torch.set_num_threads(1)
    d = rows(run, cell, span, r, L)   # the full archive, or the layer file of the Hugging Face dataset
    if d is None: return r, None, None
    sc = json.load(open(f'{run}/{cell}/scores/{span}/{r}.json')); A, Bb = [], []
    for k, v in d.items():
        s = sc.get(k)
        if s is None or not RULE(cell, span, s): continue
        (A if int(k.split('_q')[1]) % 2 == 0 else Bb).append(v.float().numpy())
    return r, (np.mean(A, 0).astype(np.float32) if len(A) >= 25 else None), (np.stack(Bb).astype(np.float32) if len(Bb) >= 25 else None)

def ident(refs, tests):
    n = sum(len(t) for t in tests); top1 = top5 = 0
    for i, S in enumerate(tests):
        rk = (S > S[:, i][:, None]).sum(1); top1 += (rk == 0).sum(); top5 += (rk < 5).sum()
    return dict(top1=float(top1 / n), top5=float(top5 / n), n_blocks=int(n), n_personas=len(refs))

if __name__ == '__main__':
    import torch
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--run', required=True)
    ap.add_argument('--opener', default=os.path.join(C.REPO, 'vectors', 'qwen3-32b', 'directions_L32.pt')); ap.add_argument('--out', default=C.OUT)
    ap.add_argument('--roles', default=os.path.join(C.REPO, 'data', 'roles', 'role_list.json')); ap.add_argument('--np', type=int, default=8)
    A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
    roles_all = sorted(json.load(open(A.roles)))
    op = torch.load(A.opener, map_location='cpu', weights_only=False)['vectors']['opener'].float().numpy(); op = op / np.linalg.norm(op)
    tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-32B'); WORD = word_tokens(tok.batch_decode([[i] for i in range(V)]))
    res = {}
    for cell, span in CELLS:
        key = f'{cell}/{span}'; res[key] = {}
        REF, TEST = [], []
        for r in roles_all:
            p = C.ref_path(A.profiles, cell, r)
            if p is None: continue
            X = C.load(p); ok = X[f'{span}_has'] & np.array([RULE(cell, span, s) for s in X[f'score_{span}']]); a, b = ok & (X['q'] % 2 == 0), ok & (X['q'] % 2 == 1)
            if a.sum() < 25 or b.sum() < 25: continue
            REF.append(np.asarray(X[span][a].sum(0)).ravel() / a.sum()); TEST.append(X[span][b])
        Q = np.stack(REF).astype(np.float64) * WORD; Q = Q / Q.sum(1, keepdims=True); LQ = (np.log(Q + EPS) * WORD).astype(np.float32).T
        scores = [np.asarray(X @ LQ) / np.maximum(np.asarray(X @ WORD).ravel(), 1e-12)[:, None] for X in TEST]; res[key]['logits'] = ident(REF, scores); print(key, 'logits', res[key]['logits'], flush=True)
        A_, T_ = [], []
        with ProcessPoolExecutor(A.np) as ex:
            for r, a, b in ex.map(act_one, [(A.run, cell, span, r) for r in roles_all]):
                if a is None or b is None: continue
                A_.append(a); T_.append(b)
        A_ = np.stack(A_)
        if (cell, span) == ('prefill_only', 'think'): P = lambda x: x - (x @ op)[..., None] * op; A_ = P(A_); T_ = [P(t) for t in T_]
        mu = A_.mean(0); Rc = A_ - mu; scores = [-(((t - mu)[:, None, :] - Rc[None]) ** 2).sum(2) for t in T_]; res[key]['activations'] = ident(A_, scores); print(key, 'activations', res[key]['activations'], flush=True)
        json.dump(res, open(f'{A.out}/blind_id.json', 'w'), indent=1)
