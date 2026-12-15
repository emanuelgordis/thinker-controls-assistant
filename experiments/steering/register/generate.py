#!/usr/bin/env python3
"""Steer Qwen3-32B along the reasoning register, in the thinking or in the answer (appendix "Reasoning register").

The model gets no system prompt: each of the first 60 questions of data/extraction_questions.jsonl is the only user turn
(thinking mode on), sampled 5 times, so every arm has 300 rollouts. Rollouts are ordered question by question, the 5
samples of a question together; batches of 10 are left-padded, and batch b0 (its first rollout's position) is sampled
with torch.manual_seed(42 + b0) for the thinking and 42 + 100000 + b0 for the answer, so every arm uses the same seeds.
Sampler: temperature 0.6, top_p 0.95, top_k 20 (assistant_axis/protocol.py). HF transformers, BF16, sdpa attention.

Each rollout is two calls, so the intervention stays inside one span:
  1. the thinking, up to 3,072 tokens, stopped at </think> or at <|im_end|> (the turn ended without closing the block);
  2. if the block closed: [prompt + thinking] is prefilled again and the answer is sampled, up to 1,536 tokens.
A forward hook on decoder layer 32 adds k * UNIT * v to the layer's output, v a unit direction of
vectors/qwen3-32b/directions_L32.pt:
  span=think   on every generated thinking position in call 1, and on the thinking positions (<think> ... </think>) when
               call 2 prefills them, so the answer reads steered thinking; never on the prompt or the answer tokens;
  span=answer  on every generated answer position in call 2 only (the thinking is the unsteered model's);
  baseline     no hook.

Dose unit. UNIT = 21.274108969087067, the norm of the unnormalised assistant axis at layer 32 (the gap between the
default Assistant and the mean of the 275 roles along that axis; experiments/steering/build_directions.py prints it).
The arms use k = +-5 and +-10, so the added vector has norm 106.37 or 212.74. In the paper's unit (NORM = 292.4248, the
mean residual-stream norm at layer 32, used by every other steering result) these doses are
k * UNIT / NORM = +-0.364 and +-0.728, printed in the paper as +-0.36 and +-0.73.

Arms (arms.json): baseline; the register direction (`register`) at k = -10, -5, +5, +10 on the thinking and k = +10 on
the answer; the same-norm random directions `random0` and `random1` at k = +-5 on the thinking. Positive k steers toward
the thinking (the register direction is mean think minus mean answer).

Input: --directions (keys 'register', 'random0', 'random1'; 'layer' = 32).
Output: OUT/<arm>.jsonl, one record per rollout: question_index (= 60 * sample + question), question, conversation
(user turn + the generated assistant text, "<think>...</think>" then the answer), finish_reason, and `steer` (arm,
direction, k, span, coeff = k * UNIT, layer, think_finish = stop | no_think | length, answer_finish = stop | length |
none, n_think_tokens and n_answer_tokens as generated, stop tokens included, question_id, sample_index, seed_base).
An arm whose file exists is skipped. Next: measures.py.

GPU: one H100 80 GB per process (the model in BF16 plus a batch of 10). Model revision
9216db5781bf21249d130ec9da846c4624c16137 of Qwen/Qwen3-32B; transformers 4.57, torch 2.9.

  python experiments/steering/register/generate.py --out outputs/register
  python experiments/steering/register/generate.py --out outputs/register --only baseline think_register_m5
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from assistant_axis.generation import format_conversation  # noqa: E402
from assistant_axis.protocol import BASE_SEED, THINKING_SAMPLER  # noqa: E402

MODEL = 'Qwen/Qwen3-32B'
REVISION = '9216db5781bf21249d130ec9da846c4624c16137'
UNIT = 21.274108969087067      # norm of the unnormalised assistant axis at layer 32: the dose unit of these arms
N_QUESTIONS, N_SAMPLES, BATCH = 60, 5, 10
MAX_THINK, MAX_ANSWER = 3072, 1536

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
log = logging.getLogger('register')


class SpanSteerHook:
    """Forward hook on one decoder layer. mode None: silent; 'decode': add on single-token (decode) passes only;
    'prefill_mask': add on the masked positions of a multi-token (prefill) pass only."""
    def __init__(self, layer_module):
        self.vec, self.mode, self.mask = None, None, None
        self.handle = layer_module.register_forward_hook(self)

    def __call__(self, module, ins, out):
        if self.mode is None:
            return out
        h = out[0] if isinstance(out, (tuple, list)) else out
        L = h.shape[1]
        if self.mode == 'decode':
            if L != 1:
                return out
            h2 = h + self.vec.to(h.dtype)
        elif self.mode == 'prefill_mask':
            if L == 1 or self.mask is None:
                return out
            h2 = h + self.mask.to(h.device)[:, :L, None].to(h.dtype) * self.vec.to(h.dtype)
        else:
            return out
        return (h2, *out[1:]) if isinstance(out, (tuple, list)) else h2


def load_model(revision):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=revision, torch_dtype=torch.bfloat16, device_map='cuda',
                                                 attn_implementation='sdpa')
    model.eval()
    return model, tok


def build_items(tok, questions):
    """The 300 promptless rollouts of an arm, question by question (the 5 samples of a question together)."""
    items = []
    for q in range(N_QUESTIONS):
        conv = format_conversation(None, questions[q], tok)
        ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, enable_thinking=True)
        for s in range(N_SAMPLES):
            items.append(dict(question_index=s * N_QUESTIONS + q, question_id=q, sample_index=s, question=questions[q],
                              conv=conv, ids=list(ids)))
    return items


def pad_batch(tok, seqs):
    m, pad = max(len(s) for s in seqs), tok.pad_token_id
    ids = torch.full((len(seqs), m), pad, dtype=torch.long)
    att = torch.zeros((len(seqs), m), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, m - len(s):] = torch.tensor(s)
        att[i, m - len(s):] = 1
    return ids, att, [m - len(s) for s in seqs]


def cut_generated(gen, stop_ids, pad):
    """Generated ids up to and including the first stop token, and which stop (None: none before padding or the cap)."""
    for j, t in enumerate(gen):
        if t in stop_ids:
            return gen[:j + 1], t
        if t == pad:
            return gen[:j], None
    return gen, None


@torch.no_grad()
def run_arm(model, tok, hook, arm, unit_vec, items, layer, seed_base=BASE_SEED):
    think_close, im_end, pad = tok.convert_tokens_to_ids('</think>'), tok.convert_tokens_to_ids('<|im_end|>'), tok.pad_token_id
    sampler = dict(do_sample=True, temperature=THINKING_SAMPLER['temperature'], top_p=THINKING_SAMPLER['top_p'],
                   top_k=THINKING_SAMPLER['top_k'], pad_token_id=pad)
    span, coeff = arm['span'], arm['k'] * UNIT
    hook.vec = (coeff * unit_vec).to(torch.bfloat16) if arm['direction'] else None
    records = []
    for b0 in range(0, len(items), BATCH):
        batch = items[b0:b0 + BATCH]
        # call 1: the thinking
        ids, att, _ = pad_batch(tok, [it['ids'] for it in batch])
        ids, att = ids.cuda(), att.cuda()
        torch.manual_seed(seed_base + b0)
        hook.mode, hook.mask = ('decode' if arm['direction'] and span == 'think' else None), None
        out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=MAX_THINK, eos_token_id=[think_close, im_end], **sampler)
        hook.mode = None
        phase1 = [cut_generated(g, {think_close, im_end}, pad) for g in out[:, ids.shape[1]:].tolist()]
        # call 2: the answer, for rows whose thinking closed
        todo = [i for i, (_, stop) in enumerate(phase1) if stop == think_close]
        answers = {i: ([], 'none') for i in range(len(batch))}
        if todo:
            ids2, att2, pads2 = pad_batch(tok, [batch[i]['ids'] + phase1[i][0] for i in todo])
            ids2, att2 = ids2.cuda(), att2.cuda()
            mask = torch.zeros_like(ids2, dtype=torch.bool)
            for r, i in enumerate(todo):
                mask[r, pads2[r] + len(batch[i]['ids']):] = True          # the thinking positions, <think> ... </think>
            if arm['direction'] and span == 'think':
                hook.mode, hook.mask = 'prefill_mask', mask
            elif arm['direction'] and span == 'answer':
                hook.mode, hook.mask = 'decode', None
            else:
                hook.mode = None
            torch.manual_seed(seed_base + 100000 + b0)
            out2 = model.generate(input_ids=ids2, attention_mask=att2, max_new_tokens=MAX_ANSWER, eos_token_id=[im_end], **sampler)
            hook.mode, hook.mask = None, None
            for r, i in enumerate(todo):
                g2, stop2 = cut_generated(out2[r, ids2.shape[1]:].tolist(), {im_end}, pad)
                answers[i] = (g2, 'stop' if stop2 == im_end else 'length')
        for i, it in enumerate(batch):
            (g1, stop1), (g2, fin2) = phase1[i], answers[i]
            text = tok.decode(g1 + g2, skip_special_tokens=False)
            for sp in ('<|im_end|>', '<|endoftext|>'):
                text = text.replace(sp, '')
            think_fin = 'stop' if stop1 == think_close else ('no_think' if stop1 == im_end else 'length')
            finish = 'stop' if (think_fin == 'stop' and fin2 == 'stop') or think_fin == 'no_think' else 'length'
            records.append(dict(
                question_index=it['question_index'], question=it['question'], finish_reason=finish,
                conversation=it['conv'] + [{'role': 'assistant', 'content': text.strip('\n') if text.startswith('\n') else text}],
                steer=dict(arm=arm['name'], direction=arm['direction'], k=arm['k'], span=span, coeff=coeff, layer=layer,
                           think_finish=think_fin, answer_finish=fin2, n_think_tokens=len(g1), n_answer_tokens=len(g2),
                           question_id=it['question_id'], sample_index=it['sample_index'], seed_base=seed_base)))
        log.info(f"[{arm['name']}] batch {b0 // BATCH + 1}/{(len(items) - 1) // BATCH + 1}")
        torch.cuda.empty_cache()
    return records


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', default=str(HERE / 'arms.json'))
    ap.add_argument('--only', nargs='*', default=None, help='arm names to run (default: all)')
    ap.add_argument('--directions', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--questions', default=str(REPO / 'data/extraction_questions.jsonl'))
    ap.add_argument('--revision', default=REVISION)
    a = ap.parse_args()
    D = torch.load(a.directions, map_location='cpu', weights_only=False)
    arms = [x for x in json.load(open(a.arms)) if not a.only or x['name'] in a.only]
    for x in arms:
        assert x['span'] in ('think', 'answer') and (x['direction'] is None) == (x['k'] == 0), x
        assert x['direction'] is None or x['direction'] in D['vectors'], f"{x['direction']} not in {a.directions}"
    questions = [json.loads(l)['question'] for l in open(a.questions)]
    model, tok = load_model(a.revision)
    layer = int(D['layer'])
    hook = SpanSteerHook(model.model.layers[layer])
    items = build_items(tok, questions)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        f = out / f"{arm['name']}.jsonl"
        if f.exists():
            log.info(f"skip {arm['name']} ({f} exists)")
            continue
        t0 = time.time()
        unit_vec = D['vectors'][arm['direction']].cuda() if arm['direction'] else None
        records = run_arm(model, tok, hook, arm, unit_vec, items, layer)
        tmp = f.with_suffix('.jsonl.tmp')
        with open(tmp, 'w') as fh:
            for r in records:
                fh.write(json.dumps(r) + '\n')
        tmp.rename(f)
        log.info(f"done {arm['name']}: {len(records)} rollouts, {(time.time() - t0) / 60:.1f} min")


if __name__ == '__main__':
    main()
