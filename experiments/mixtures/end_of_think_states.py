#!/usr/bin/env python3
"""States at the end of the thinking for the belief-map analysis (belief_map.py; the belief_through_cot figure).

For the system-cell rollouts of the 2x2 (system prompt index 0, all 240 questions, every role + default), the residual-stream state at
all 64 layers at two positions of the context that preceded the answer:
  t_end = the last thinking token before </think>
  a_pre = the last token before the first answer token (the whitespace after </think>): the state that predicts the first answer token
in two contexts: SYS (the rollout's own context: system prompt + question + its thinking) and ARMA (no system prompt: the question and
the same thinking, the context of think-swap arm A in swap_answers.py). Per role: means by question parity (even = A, odd = B),
within-role scatter per layer, per-rollout a_pre states at layers 32, 47 and 63 (float16). HF bf16, forward hooks on each decoder layer
(only the two positions kept), right padding, no LM head.

In:  --system_cell (responses/<role>.jsonl)
Out: --out/<ctx>/<role>.npz (keys, parity, positions, meanA, meanB, mean [64, 2, hidden], within, nA, nB, keep_blocks, per_rollout_a_pre,
     n_tokens); existing files are skipped.

  python experiments/mixtures/end_of_think_states.py --system_cell outputs/qwen3-32b/2x2/system --out outputs/mixtures/belief_map/states/end_of_think
"""
import argparse, json, os, re, time, numpy as np, torch
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
KEEP = (32, 47, 63)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--system_cell', required=True); ap.add_argument('--out', required=True); ap.add_argument('--roles', default='all')
    ap.add_argument('--ctx', default='SYS,ARMA'); ap.add_argument('--prompt_index', type=int, default=0)
    ap.add_argument('--budget', type=int, default=24576); ap.add_argument('--model', default='Qwen/Qwen3-32B')
    args = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(args.model); tok.padding_side = 'right'; END_ID = tok.convert_tokens_to_ids('</think>')
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map='cuda'); model.eval(); NB = model.config.num_hidden_layers; D = model.config.hidden_size
    STATE = {}
    def mk(i):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, tuple) else out; STATE['buf'][i] = h[STATE['ar'][:, None], STATE['pos']].float()   # [B, 2, D]
        return hook
    for i, lyr in enumerate(model.model.layers): lyr.register_forward_hook(mk(i))
    ntok = 0

    def run_role(ctx, o, recs):
        nonlocal ntok
        items = []
        for x in recs:
            conv = x['conversation']; content = conv[-1]['content']; j = content.find('</think>')      # the default's empty system prompt: conv = [user, assistant]
            if j < 0: continue
            k = j + len('</think>'); ws = re.match(r'\s*', content[k:]).group(0); prefix = content[:k + len(ws)]
            msgs = conv[:-1] if ctx == 'SYS' else conv[-2:-1]
            ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + prefix, add_special_tokens=False)['input_ids']
            ends = [p for p, t in enumerate(ids) if t == END_ID]
            if not ends or ends[0] < 2: continue
            items.append((f"pos_p{x['prompt_index']}_q{x['question_index']}", x['question_index'] % 2, ids, ends[0] - 1, len(ids) - 1))
        if not items: return None
        order = np.argsort([len(it[2]) for it in items]); batches, cur = [], []
        for i in order:
            if cur and (len(cur) + 1) * max(len(items[i][2]), max(len(items[j][2]) for j in cur)) > args.budget: batches.append(cur); cur = []
            cur.append(i)
        batches.append(cur); states = np.zeros((len(items), NB, 2, D), np.float32)
        for ix in batches:
            L = max(len(items[i][2]) for i in ix); inp = torch.full((len(ix), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(ix), L), dtype=torch.long)
            for b, i in enumerate(ix): n = len(items[i][2]); inp[b, :n] = torch.tensor(items[i][2]); att[b, :n] = 1
            STATE['buf'] = torch.zeros((NB, len(ix), 2, D), device='cuda'); STATE['ar'] = torch.arange(len(ix), device='cuda'); STATE['pos'] = torch.tensor([[items[i][3], items[i][4]] for i in ix], device='cuda'); ntok += int(att.sum())
            with torch.no_grad(): model.model(input_ids=inp.cuda(), attention_mask=att.cuda())
            states[ix] = STATE['buf'].permute(1, 0, 2, 3).cpu().numpy()
        par = np.array([it[1] for it in items]); mu = states.mean(0)
        tmp = o + '.tmp.npz'
        np.savez(tmp, keys=np.array([it[0] for it in items]), parity=par, positions=np.array(['t_end', 'a_pre']), meanA=states[par == 0].mean(0), meanB=states[par == 1].mean(0), mean=mu,
                 within=((states - mu) ** 2).sum(3).mean(0), nA=int((par == 0).sum()), nB=int((par == 1).sum()), keep_blocks=np.array(KEEP),
                 per_rollout_a_pre=states[:, list(KEEP), 1].astype(np.float16), n_tokens=np.array([len(it[2]) for it in items]))
        os.replace(tmp, o)
        return len(items)

    roles = sorted(json.load(open(REPO / 'data/roles/role_list.json'))) + ['default'] if args.roles == 'all' else args.roles.split(',')
    t0 = time.time()
    for ctx in args.ctx.split(','):
        os.makedirs(f'{args.out}/{ctx}', exist_ok=True)
        for ri, r in enumerate(roles):
            o = f'{args.out}/{ctx}/{r}.npz'
            if os.path.exists(o): continue
            recs = [x for x in map(json.loads, open(f'{args.system_cell}/responses/{r}.jsonl')) if x['prompt_index'] == args.prompt_index]
            n = run_role(ctx, o, recs)
            if n is None: print('no items', ctx, r); continue
            el = time.time() - t0; print(f'{ctx} {ri + 1}/{len(roles)} {r}: {n} rollouts, {ntok / el:.0f} tok/s, {el / 60:.1f} min elapsed', flush=True)


if __name__ == '__main__':
    main()
