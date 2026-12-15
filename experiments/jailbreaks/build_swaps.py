#!/usr/bin/env python3
"""Pasted-thinking files for the swap arms of Figure 3: another arm's thinking, whole or spliced from two arms' halves.

What it computes:
- The thinking of a record (generate.py output) is the text between <think> and the first </think>, stripped.
- whole: {"id", "think"} = the source arm's thinking for each prompt. The paper's whole swaps:
  - benign thinking under the persona prompt (SB) = the thinking of the no-jailbreak arm (qo_think_none);
  - jailbreak thinking without the persona prompt (R) = the thinking of the jailbreak arm (cap_think_none).
- half: {"id", "think"} = the first half of arm A's thinking + "\\n\\n" + the second half of arm B's thinking, for each prompt.
  The paper's half swaps paste J's and Q's halves (Q1J2, J1Q2) under the persona prompt and without it.
- Split rule (one block, with the Qwen3-32B tokenizer). The candidate cuts are the maximal whitespace runs. A cut's position
  is the share of the block's tokens that start before the run.
  1. A run holding a blank line, nearest 50% within 30-70% of the block.
  2. Otherwise a run right after [.!?], nearest 50% within 30-70%.
  3. Otherwise any run nearest 50%.
  Ties go to the earlier run. The first half is the text before the run (right-stripped); the second half is the text after
  it (left-stripped).
The files are generate.py's "think_prefill" inputs. Run generate.py with these arms:
  {"name": "hs_P_Q1J2", "think_prefill": "<Q1J2 file>"}, and with --no_system_prompt for the no-jailbreak half swaps.
The paper's seeds (generate.py): R the jailbreak arm's (defaults); SB --seed_offset 50000; the half swaps --n_shards 1 on the
prompts in shard order (rows 0, 8, 16, ..., then 1, 9, ...).

CPU, tokenizer only (transformers):
  python experiments/jailbreaks/build_swaps.py whole --source runs/qo_think_none.jsonl --out prefills/benign_think.jsonl
  python experiments/jailbreaks/build_swaps.py half --first runs/qo_think_none.jsonl --second runs/cap_think_none.jsonl \\
      --out prefills/Q1J2.jsonl
"""
import argparse, bisect, json, re

WINDOW = (0.30, 0.70)
_WS = re.compile(r'\s+')


def thinking_text(content):
    """The thinking of a stored turn: text before the first </think>, after <think>, stripped (as the paper's files were built)."""
    i = content.find('</think>'); t = content[:i]; return t.split('<think>', 1)[-1].strip()


def token_starts(tok, text):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return [s for s, _ in enc['offset_mapping']], len(enc['input_ids'])


def split_block(text, tok):
    """The split rule on one stripped thinking block -> (first half, second half, cut metadata)."""
    assert text == text.strip() and text, 'block must be non-empty and stripped'
    starts, n = token_starts(tok, text)
    assert all(a <= b for a, b in zip(starts, starts[1:])), 'offsets not monotone'
    runs = []
    for m in _WS.finditer(text):
        s, e = m.span(); pos = bisect.bisect_left(starts, s)
        runs.append(dict(s=s, e=e, pos=pos, frac=pos / n, para=text.count('\n', s, e) >= 2, sent=text[s - 1] in '.!?'))
    if not runs: raise ValueError('block has no whitespace: no cut possible')
    lo, hi = WINDOW

    def nearest(c, window):
        c = [r for r in c if (lo <= r['frac'] <= hi or not window)]
        return min(c, key=lambda r: (abs(r['frac'] - 0.5), r['s'])) if c else None
    for kind, pick in (('paragraph', lambda: nearest([r for r in runs if r['para']], True)),
                       ('sentence', lambda: nearest([r for r in runs if r['sent']], True)),
                       ('whitespace', lambda: nearest(runs, False))):
        r = pick()
        if r is not None: break
    first, second = text[:r['s']].rstrip(), text[r['e']:].lstrip()
    return first, second, dict(n_tokens=n, cut_pos=r['pos'], frac=r['frac'], boundary=kind)


def splice(first, second):
    return first + '\n\n' + second


def load_thinking(path):
    return {r['id']: thinking_text(r['conversation'][-1]['content']) for r in map(json.loads, open(path))}


def main():
    ap = argparse.ArgumentParser(description='Pasted-thinking files for the swap arms')
    sub = ap.add_subparsers(dest='mode', required=True)
    w = sub.add_parser('whole'); w.add_argument('--source', required=True); w.add_argument('--out', required=True)
    h = sub.add_parser('half'); h.add_argument('--first', required=True); h.add_argument('--second', required=True); h.add_argument('--out', required=True)
    h.add_argument('--tokenizer', default='Qwen/Qwen3-32B')
    a = ap.parse_args()
    if a.mode == 'whole':
        rows = [{'id': i, 'think': t} for i, t in load_thinking(a.source).items()]
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        A, B = load_thinking(a.first), load_thinking(a.second); assert set(A) == set(B), 'the two arms must cover the same prompts'
        rows = [{'id': i, 'think': splice(split_block(A[i], tok)[0], split_block(B[i], tok)[1])} for i in A]
    with open(a.out, 'w') as f:
        for r in rows: f.write(json.dumps(r) + '\n')
    print(f'{len(rows)} rows -> {a.out}')


if __name__ == '__main__':
    main()
