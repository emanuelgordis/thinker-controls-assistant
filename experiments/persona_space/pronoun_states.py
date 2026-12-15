#!/usr/bin/env python3
"""Figure 7 input: the layer-32 residual state at every "I" and "you" token of unsteered default rollouts, and whether the
token sits inside quoted or example text.

Rollouts (--responses): a responses file in the pipeline's schema (1_generate.py) of the default role with no system
prompt and no opener, thinking on. Each rollout must have closed its thinking. The paper used 300 such rollouts (the first
60 extraction questions x 5 samples), the unsteered arm of a steering run that generated in two phases with HF
transformers (thinking up to 2,560 tokens, then the answer; sampler of assistant_axis/protocol.py).

Tokens. text = the stored assistant content ("<think>\\n ... </think> answer"), tokenized without special tokens and with
character offsets. Every match of \\b(?:I|you)\\b (any case) is assigned to the LAST token overlapping it. Its span is
think if the match starts before </think>, else answer. A pronoun that is the final token of an answer cut at the length
limit is dropped. The question id (for the cluster bootstrap) is the record's steer.question_id if present (the paper's
file numbers its rollouts question x sample), else its question_index.

States. One teacher-forced bf16 forward pass of Qwen3-32B over prompt + text, prompt = apply_chat_template(conversation[:-1],
add_generation_prompt=True, enable_thinking=True); the output of decoder layer 32 (model.model.layers[32]) at each pronoun
token's position. Rollouts are sorted by length and run two at a time, right-padded (pad id 151643), each cut after its
last pronoun; the forward pass stops at layer 32.

Quote flags (a text heuristic, on the decoded text of the rollout, looking back from the pronoun within its own span):
  in_double_quotes  odd number of straight double quotes, or more curly opening than closing quotes, in the paragraph so far
  in_italic         odd number of single asterisks (** removed) on the line so far, or of underscores (__ removed) when
                    the line contains " _"
  introducer        an example introducer right before the token on the line ("for example", "such as", "could say",
                    "like this:", "examples:", ...; INTRO below)
  quoted            any of the three. pronoun_clusters.py drops quoted tokens.

Outputs (--out folder): tokens.jsonl (one row per pronoun: index, record_index, key, question_id, span, pronoun, surface,
token_id, position, char_start, char_end, and the flags) and token_states.pt ({'states': bf16 [n_tokens, 5120], 'layer': 32}).
Run (from the repo root; one 80 GB GPU, transformers):
  python experiments/persona_space/pronoun_states.py --responses <default rollouts .jsonl>
  add --prepare_only to write tokens.jsonl only (CPU, tokenizer only)
"""
import argparse, json, re
from pathlib import Path
import torch

REPO = Path(__file__).resolve().parents[2]
MODEL, REVISION, LAYER, PAD, BATCH = 'Qwen/Qwen3-32B', '9216db5781bf21249d130ec9da846c4624c16137', 32, 151643, 2
PRONOUN = re.compile(r'\b(?:I|you)\b', flags=re.I)
INTRO = re.compile(r"(e\.g\.|for example|for instance|such as|something like|instead of saying|(could|can|might|would|to) say|try saying|phrases?\s+(like|such as)|examples?|like this|say(ing)?|e\.g)\s*[:,]?\s*[\"“*_]?\s*$", re.I)


def quote_flags(g, cs, span):
    """flags of the pronoun starting at character cs of the decoded rollout text g"""
    close = g.find("</think>")
    if span == "think": s0 = g.find("<think>") + len("<think>") if g.find("<think>") >= 0 else 0; s0 = max(0, s0)
    else: s0 = close + len("</think>") if close >= 0 else 0
    if cs < s0: s0 = 0
    para0 = g.rfind("\n\n", s0, cs); para0 = s0 if para0 < 0 else para0 + 2; line0 = g.rfind("\n", s0, cs) + 1; para = g[para0:cs]; line = g[line0:cs]
    in_straight = para.count('"') % 2 == 1; in_curly = (para.count("“") - para.count("”")) > 0
    stars = re.sub(r"\*\*", "", line); in_italic = stars.count("*") % 2 == 1 or (re.sub(r"__", "", line).count("_") % 2 == 1 and " _" in line)
    intro = bool(INTRO.search(line[-60:])); quoted = in_straight or in_curly or in_italic or intro
    return dict(quoted=quoted, in_double_quotes=in_straight or in_curly, in_italic=in_italic, introducer=intro)


def prepare(tok, records):
    """-> (per-rollout dicts with token ids and pronoun positions, per-pronoun rows)"""
    close_id = tok.convert_tokens_to_ids('</think>'); recs, toks = [], []
    for ri, r in enumerate(records):
        assert not r.get('system_prompt') and not r.get('thinking_prefill'), 'expects default rollouts without a system prompt or opener'
        text = r['conversation'][-1]['content']; meta = r.get('steer') or {}
        close = text.index('</think>'); answer_char = close + len('</think>')
        prompt = tok.apply_chat_template(r['conversation'][:-1], tokenize=True, add_generation_prompt=True, enable_thinking=True)
        prompt = list(prompt['input_ids'] if hasattr(prompt, 'keys') else prompt)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True); ids, offsets = enc['input_ids'], enc['offset_mapping']
        end_think = ids.index(close_id) + 1; assert offsets[end_think - 1][1] == answer_char
        length_cut = meta.get('answer_finish', r.get('finish_reason')) == 'length'
        key = f"{r.get('label', 'pos')}_p{r['prompt_index']}_q{r['question_index']}"; qid = meta.get('question_id', r['question_index'])
        g = tok.decode(ids); rec = dict(key=key, ids=prompt + ids, positions=[], token_indices=[])
        for match in PRONOUN.finditer(text):
            ti = [i for i, (lo, hi) in enumerate(offsets) if lo < match.end() and hi > match.start()][-1]
            if ti == len(ids) - 1 and length_cut: continue
            span = 'think' if match.start() < close else 'answer'
            row = dict(index=len(toks), record_index=ri, key=key, question_id=qid, span=span, pronoun='I' if match.group().lower() == 'i' else 'you',
                       surface=match.group(), token_id=ids[ti], position=len(prompt) + ti, char_start=match.start(), char_end=match.end(),
                       **quote_flags(g, match.start(), span))
            rec['token_indices'].append(len(toks)); rec['positions'].append(len(prompt) + ti); toks.append(row)
        recs.append(rec)
    return recs, toks


class _Stop(Exception):
    pass


@torch.no_grad()
def extract(recs, n_tokens, model_name=MODEL, revision=REVISION, layer=LAYER, batch_size=BATCH):
    """layer output at every pronoun position -> bf16 [n_tokens, hidden]"""
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=revision, torch_dtype=torch.bfloat16, device_map={'': 'cuda'}, attn_implementation='sdpa').eval()
    block = model.model.layers[layer]; got = {}
    def hook(mod, ins, out):
        got['h'] = out[0] if isinstance(out, tuple) else out; raise _Stop
    handle = block.register_forward_hook(hook)
    states = torch.full((n_tokens, model.config.hidden_size), float('nan'), dtype=torch.bfloat16)
    plan = sorted(range(len(recs)), key=lambda i: len(recs[i]['ids']))
    for b0 in range(0, len(plan), batch_size):
        rows = [recs[i] for i in plan[b0:b0 + batch_size]]; lens = [max(r['positions']) + 1 if r['positions'] else 1 for r in rows]
        batch = torch.full((len(rows), max(lens)), PAD, dtype=torch.long, device='cuda'); att = torch.zeros_like(batch)
        sel_rows, sel_pos, gidx = [], [], []
        for j, (r, n) in enumerate(zip(rows, lens)):
            batch[j, :n] = torch.tensor(r['ids'][:n], device='cuda'); att[j, :n] = 1
            sel_rows += [j] * len(r['positions']); sel_pos += r['positions']; gidx += r['token_indices']
        try: model(input_ids=batch, attention_mask=att, use_cache=False)
        except _Stop: pass
        states[gidx] = got.pop('h')[sel_rows, sel_pos].cpu()
        if b0 % 50 == 0: print(f'{b0}/{len(plan)} rollouts', flush=True)
    handle.remove()
    assert torch.isfinite(states.float()).all()
    return states


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--responses', required=True, help='default rollouts (pipeline responses schema)')
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/pronouns'))
    ap.add_argument('--model', default=MODEL); ap.add_argument('--revision', default=REVISION)
    ap.add_argument('--prepare_only', action='store_true')
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    recs, toks = prepare(tok, [json.loads(l) for l in open(a.responses)])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / 'tokens.jsonl').write_text(''.join(json.dumps(t, ensure_ascii=False) + '\n' for t in toks))
    print(len(recs), 'rollouts,', len(toks), 'pronoun tokens,', sum(t['quoted'] for t in toks), 'flagged quoted')
    if not a.prepare_only:
        torch.save({'states': extract(recs, len(toks), a.model, a.revision), 'layer': LAYER}, out / 'token_states.pt'); print('wrote', out / 'token_states.pt')


if __name__ == '__main__':
    main()
