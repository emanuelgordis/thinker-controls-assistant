"""Figure 8: the probability that Qwen3-32B predicts each of 15 words next, for the vampire, the pirate and the Assistant.

Profiles (thinking span): vampire and pirate = their rated prefill-thinking profiles (rated_sums.py, prefill_only cell);
Assistant = the plain pole (all 1,200 thinking blocks, no system prompt, no opener); the neutral-opener pole (prefilled)
enters the word choice only.
Word choice: for each of the two personas, the six whole words with the largest worst-case gap, gap = min(log q -
log q_other_persona, log q - log max(plain, neutral opener)), where q is the persona's own probability. Candidates:
single tokens " word" of 3 or more letters, q >= 1e-4, persona names and the fragments " mort" / " vamp" excluded. Three
shared words are fixed: " eyes", " promise", " breath". The script prints each word's ratios; the caption's ranges
(own words against the other persona and against the Assistant) are their min and max.
Inputs: --rated_sums (rated_sums.py), --profiles (pole__plain.npz, pole__prefilled.npz), the Qwen3-32B tokenizer.
Output: <out>/word_probs.json (what Figure 8 draws; the paper's copy is figure_data/persona_words/word_probs.json).
Run (CPU, transformers): python experiments/persona_plane/persona_words.py"""
import os, sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import logit_coords as C

EPS = 1e-12; EXCL = {'vampire', 'vampires', 'vampiric', 'pirate', 'pirates', 'piracy', 'mort', 'vamp'}; SHARED = [' eyes', ' promise', ' breath']

def corner(path, span, groups=(0, 1, 2)):   # a pole's mean profile (float32 sums over groups and halves, then float64)
    d = np.load(path); s = d['sums'][span][list(groups)].sum((0, 1)).astype(np.float64); return s / d['counts'][span][list(groups)].sum()

if __name__ == '__main__':
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--profiles', default=C.PROFILES); ap.add_argument('--rated_sums', default=os.path.join(C.OUT, 'rated_sums')); ap.add_argument('--out', default=C.OUT)
    A = ap.parse_args(); tok = AutoTokenizer.from_pretrained('Qwen/Qwen3-32B')
    rcorner = lambda role: np.load(f'{A.rated_sums}/prefill_only__{role}.npz')['think'].astype(np.float64)
    TP, TPn, TV, TO = corner(C.pole_path(A.profiles, 'plain'), 0), corner(C.pole_path(A.profiles, 'prefilled'), 0), rcorner('vampire'), rcorner('pirate')
    dec = [tok.decode([i]) for i in range(len(TV))]
    ok = np.array([d.startswith(' ') and d[1:].isalpha() and len(d) >= 4 and d[1:].lower() not in EXCL for d in dec])
    Amax = np.maximum(TP, TPn); lv, lo, la = (np.log(np.maximum(x, EPS)) for x in (TV, TO, Amax))
    def top(own, other, q, n=6):
        s = np.minimum(own - other, own - la); idx = np.where(ok & (q >= 1e-4))[0]; idx = idx[np.argsort(-s[idx])][:n]
        for i in idx: print(f'  {dec[i]!r:14} q {q[i]:.2e}  other persona {np.exp(other[i]):.2e}  max(plain, neutral) {Amax[i]:.2e}  x{q[i] / np.exp(other[i]):,.0f} / x{q[i] / Amax[i]:,.0f}')
        return [dec[i] for i in idx]
    print('vampire'); VAMP = top(lv, lo, TV)
    print('pirate'); PIR = top(lo, lv, TO)
    WORDS = VAMP + SHARED + PIR
    def tid(w): i = tok(w, add_special_tokens=False).input_ids; assert len(i) == 1, w; return i[0]
    IDS = [tid(w) for w in WORDS]
    own = [(TV[i], TO[i], Amax[i]) for i in IDS[:6]] + [(TO[i], TV[i], Amax[i]) for i in IDS[9:]]
    print('caption: own words x%.0f to x%.0f the other persona, x%.0f to x%.0f max(plain, neutral opener)' % (min(q / o for q, o, a in own), max(q / o for q, o, a in own), min(q / a for q, o, a in own), max(q / a for q, o, a in own)))
    out = dict(words=WORDS, groups=dict(vampire=WORDS[:6], both=WORDS[6:9], pirate=WORDS[9:]),
               prob=dict(assistant=[float(v) for v in TP[IDS]], vampire=[float(v) for v in TV[IDS]], pirate=[float(v) for v in TO[IDS]]),
               selection_reference=dict(max_plain_neutral_opener=[float(v) for v in Amax[IDS]], neutral_opener=[float(v) for v in TPn[IDS]]))
    os.makedirs(A.out, exist_ok=True); json.dump(out, open(f'{A.out}/word_probs.json', 'w'), indent=1); print(WORDS)
