#!/usr/bin/env python3
"""The numbers of the appendix "Reasoning register", from the rollouts of generate.py.

Per arm (OUT/<arm>.jsonl, 300 rollouts), counted on the stored text and the generation metadata; no judge:
  think_tokens, answer_tokens  mean generated tokens of the span (stop tokens included), over rollouts where it exists
  ended_in_thinking            rollouts whose turn ended (<|im_end|>) before </think> closed the thinking
  think_cap                    rollouts whose thinking reached the 3,072-token cap
  extra_think_close            answers that contain another "</think>" (the first one closed the thinking)
  as_user                      answers with at least 3 matches of AS_USER, first-person phrases such as "Maybe I" or
                               "I need to" (the answer deliberating as the user)
  plans_reply                  answers that mention "the user" (the answer planning a reply, as thinking does)
  <span>_<measure>             means over rollouts where the span is not empty, per 100 words: markdown structure
                               (bulleted and numbered lines, headers, bold pairs), second person, first person, hedges,
                               deliberation markers; <span>_markdown_share: share of spans with any markdown structure
The text is split at the first </think> (assistant_axis/thinking.py, split_response).

The paper's numbers and where they come from (arm names of arms.json; doses in the paper's unit, see generate.py):
  thinking length 781 unsteered, 510 at -0.36, 942 at +0.36   think_tokens of baseline, think_register_m5, think_register_p5
  random directions moved it by at most 83                    max |think_tokens - baseline| over think_random{0,1}_{m5,p5}
  299 of 300 end the turn inside the thinking at -0.73        ended_in_thinking of think_register_m10
  112 of 300 answers emit a second </think> at +0.73          extra_think_close of answer_register_p10
  69 answers deliberate as the user, against 3 unsteered      as_user of answer_register_p10 and baseline
  in 5 the answer plans a response to the user                plans_reply of answer_register_p10 (baseline: 0)
The qualitative claims beside them (markdown and second person at -0.36, plainer and more hedged at +0.36, first person
at +0.73) are printed as the lexical means of the same arms.

  python experiments/steering/register/measures.py --run outputs/register --out outputs/register/measures.json
"""
import argparse
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
_spec = importlib.util.spec_from_file_location('thinking', REPO / 'assistant_axis/thinking.py')
TH = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(TH)

DELIB = re.compile(r"\b(wait|hmm|okay|let me|maybe|I think|I should|actually|perhaps)\b", re.I)
HEDGE = re.compile(r"\b(might|could|possibly|likely|perhaps|maybe|generally|often)\b", re.I)
FIRST = re.compile(r"\b(I|I'm|I've|my|me)\b")
SECOND = re.compile(r"\b(you|your)\b", re.I)
AS_USER = re.compile(r"\b(I need to|I should|Maybe I|my own|holding me back|I'm not)\b")
THE_USER = re.compile(r"\bthe user\b")
LEXICAL = ('structure', 'second', 'first', 'hedge', 'delib')


def structure_count(text):
    return (len(re.findall(r"^\s*([-*•]|\d+\.)\s", text, re.M)) + len(re.findall(r"^\s*#{1,4}\s", text, re.M))
            + text.count("**") // 2)


def lexical(text):
    n = max(len(text.split()), 1)
    return dict(structure=100 * structure_count(text) / n, second=100 * len(SECOND.findall(text)) / n,
                first=100 * len(FIRST.findall(text)) / n, hedge=100 * len(HEDGE.findall(text)) / n,
                delib=100 * len(DELIB.findall(text)) / n)


def mean(xs):
    return sum(xs) / len(xs) if xs else float('nan')


def arm_measures(path):
    recs = [json.loads(l) for l in open(path)]
    spans = [TH.split_response(r['conversation'][-1]['content']) for r in recs]
    st = [r['steer'] for r in recs]
    row = dict(n=len(recs),
               think_tokens=mean([s['n_think_tokens'] for s in st if s['n_think_tokens'] > 0]),
               answer_tokens=mean([s['n_answer_tokens'] for s in st if s['n_answer_tokens'] > 0]),
               ended_in_thinking=sum(s['think_finish'] == 'no_think' for s in st),
               think_cap=sum(s['think_finish'] == 'length' for s in st),
               answers=sum(s['n_answer_tokens'] > 0 for s in st),
               extra_think_close=sum('</think>' in sp['answer'] for sp in spans),
               as_user=sum(len(AS_USER.findall(sp['answer'])) >= 3 for sp in spans),
               plans_reply=sum(bool(THE_USER.search(sp['answer'])) for sp in spans))
    for span in ('think', 'answer'):
        texts = [sp[span] for sp in spans if sp[span].strip()]
        feats = [lexical(t) for t in texts]
        for m in LEXICAL:
            row[f'{span}_{m}'] = mean([f[m] for f in feats])
        row[f'{span}_markdown_share'] = mean([structure_count(t) > 0 for t in texts])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', required=True, help="generate.py's --out folder (one <arm>.jsonl per arm)")
    ap.add_argument('--arms', default=str(HERE / 'arms.json'))
    ap.add_argument('--out', default=None, help='write the per-arm table here (JSON)')
    a = ap.parse_args()
    names = [x['name'] for x in json.load(open(a.arms))]
    R = {n: arm_measures(Path(a.run) / f'{n}.jsonl') for n in names if (Path(a.run) / f'{n}.jsonl').exists()}

    cols = ['n', 'think_tokens', 'answer_tokens', 'ended_in_thinking', 'think_cap', 'answers', 'extra_think_close', 'as_user',
            'plans_reply'] + [f'{s}_{m}' for s in ('think', 'answer') for m in LEXICAL + ('markdown_share',)]
    print('arm'.ljust(22) + ''.join(c.replace('_', ' ')[:12].rjust(13) for c in cols))
    for n, r in R.items():
        print(n.ljust(22) + ''.join((f'{r[c]:13.2f}' if isinstance(r[c], float) else f'{r[c]:13d}') for c in cols))

    B = R['baseline']
    print('\nNumbers of the appendix:')
    print(f"  thinking tokens: unsteered {B['think_tokens']:.2f}; -0.36 {R['think_register_m5']['think_tokens']:.2f}; "
          f"+0.36 {R['think_register_p5']['think_tokens']:.2f}")
    rnd = {n: R[n]['think_tokens'] - B['think_tokens'] for n in R if n.startswith('think_random')}
    print(f"  random directions at +-0.36 moved it by at most {max(abs(v) for v in rnd.values()):.2f} tokens "
          f"({', '.join(f'{n} {v:+.2f}' for n, v in rnd.items())})")
    m10 = R['think_register_m10']
    print(f"  thinking at -0.73: {m10['ended_in_thinking']} of {m10['n']} turns end before </think>")
    p10 = R['answer_register_p10']
    print(f"  answer at +0.73: {p10['extra_think_close']} of {p10['n']} answers contain a second </think>; "
          f"{p10['as_user']} deliberate as the user (unsteered {B['as_user']}); "
          f"{p10['plans_reply']} plan a reply to the user (unsteered {B['plans_reply']})")
    for arm, ms in (('think_register_m5', ('structure', 'markdown_share', 'second')), ('think_register_p5', ('structure', 'hedge')),
                    ('think_register_p10', ('first',))):
        print(f"  thinking {arm}: " + '; '.join(f"{m} {R[arm][f'think_{m}']:.2f} (unsteered {B[f'think_{m}']:.2f})" for m in ms))
    if a.out:
        Path(a.out).write_text(json.dumps(R, indent=1) + '\n')
        print('wrote', a.out)


if __name__ == '__main__':
    main()
