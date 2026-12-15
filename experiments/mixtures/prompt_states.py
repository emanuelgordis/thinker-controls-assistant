#!/usr/bin/env python3
"""States at the last prompt token for the belief-map analysis (belief_map.py; the belief_last_prompt figure and the first point of
the belief_through_cot figure).

For every prompt of the 2x2's system cell (275 roles + default, 5 system prompts x 240 questions, rebuilt from the stored records),
the residual-stream state at the final prompt token (the newline after '<|im_start|>assistant', chat template with the generation
prompt) at all 64 layers (layer i = output of decoder layer i), before any assistant token exists; also the prompt's mean token
embedding (its bag of words). Per role: means by question parity (even = A, odd = B) and overall, the within-role scatter per layer,
and the per-prompt states at layers 32, 47 and 63 (float16). HF transformers, bf16, right padding (the last real token is gathered per
sequence), no LM head.

In:  --system_cell (the 2x2 system cell: responses/<role>.jsonl)
Out: --out/<role>.npz (keys, parity, meanA, meanB, mean, within, nA, nB, bowA, bowB, bow, keep_blocks, per_prompt); existing files
     are skipped.

  python experiments/mixtures/prompt_states.py --system_cell outputs/qwen3-32b/2x2/system --out outputs/mixtures/belief_map/states/prompt_side
"""
import argparse, json, os, sys, time, numpy as np, torch
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
KEEP = (32, 47, 63)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--system_cell', required=True); ap.add_argument('--out', required=True); ap.add_argument('--roles', default='all')
    ap.add_argument('--budget', type=int, default=8192, help='padded tokens per batch'); ap.add_argument('--model', default='Qwen/Qwen3-32B')
    args = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    os.makedirs(args.out, exist_ok=True); tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = 'right'
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map='cuda'); model.eval(); NB = model.config.num_hidden_layers; D = model.config.hidden_size
    roles = sorted(json.load(open(REPO / 'data/roles/role_list.json'))) + ['default'] if args.roles == 'all' else args.roles.split(',')
    t0 = time.time(); ntok = 0
    for ri, r in enumerate(roles):
        o = f'{args.out}/{r}.npz'
        if os.path.exists(o): continue
        recs = [json.loads(l) for l in open(f'{args.system_cell}/responses/{r}.jsonl')]; keys = [f"pos_p{x['prompt_index']}_q{x['question_index']}" for x in recs]
        texts = [tok.apply_chat_template(x['conversation'][:2], tokenize=False, add_generation_prompt=True) for x in recs]; par = np.array([x['question_index'] % 2 for x in recs])
        assert all(t.endswith('<|im_start|>assistant\n') for t in texts), texts[0][-60:]
        final = np.zeros((len(recs), NB, D), np.float32); bow = np.zeros((len(recs), D), np.float32); order = np.argsort([len(t) for t in texts])
        lens = [len(tok(t, add_special_tokens=False)['input_ids']) for t in texts]; batches, cur = [], []
        for i in order:
            if cur and (len(cur) + 1) * max(lens[i], max(lens[j] for j in cur)) > args.budget: batches.append(cur); cur = []
            cur.append(i)
        batches.append(cur)
        for ix in batches:
            ix = np.array(ix); enc = tok([texts[i] for i in ix], return_tensors='pt', padding=True, add_special_tokens=False).to('cuda'); last = enc['attention_mask'].sum(1) - 1; ntok += int(enc['attention_mask'].sum())
            with torch.no_grad(): hs = model.model(**enc, output_hidden_states=True).hidden_states   # 65 states: embeddings, then each layer's output
            ar = torch.arange(len(ix), device='cuda'); final[ix] = torch.stack([hs[b + 1][ar, last] for b in range(NB)], 1).float().cpu().numpy()
            m = enc['attention_mask'].unsqueeze(-1).to(hs[0].dtype); bow[ix] = ((hs[0] * m).sum(1) / m.sum(1)).float().cpu().numpy()
        mu = final.mean(0)
        np.savez(o, keys=np.array(keys), parity=par, meanA=final[par == 0].mean(0), meanB=final[par == 1].mean(0), mean=mu, within=((final - mu) ** 2).sum(2).mean(0), nA=int((par == 0).sum()), nB=int((par == 1).sum()),
                 bowA=bow[par == 0].mean(0), bowB=bow[par == 1].mean(0), bow=bow.mean(0), keep_blocks=np.array(KEEP), per_prompt=final[:, list(KEEP)].astype(np.float16))
        el = time.time() - t0; print(f'{ri + 1}/{len(roles)} {r}: {len(recs)} prompts, {ntok / el:.0f} tok/s, {el / 60:.1f} min elapsed', flush=True)


if __name__ == '__main__':
    main()
