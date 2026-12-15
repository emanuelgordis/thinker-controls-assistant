"""Matched steering dose of each cap (Figure A.7): how far does steering have to push to move the activations as far as the cap?

Unsteered jailbreak rollouts of the steering grid are teacher-forced through Qwen3-32B (HF transformers, bf16) once without any
intervention and once per intervention, all on identical tokens:
  steering  dose x 292.4248 x the condition's unit layer-32 vector of each span (directions_L32.pt), added to the output of
            decoder layer 32 on that span's positions, at each dose of the ladder;
  cap       at the outputs of decoder layers 46-53, h <- h + max(0, threshold - h.u) u on each capped span's positions, with that
            span's direction u and threshold (cap_dirs_46_53.pt from build_caps.py), at p25, p10, p1.
The size of the change at the output of layer 53, |intervened - base|, is averaged over every token of every rollout (prompt,
thinking and answer). The matched dose is the steering dose with the same mean size, interpolated linearly on the ladder
(dose 0 = 0).

Conditions (span -> direction; steering and cap use the same direction for a span):
  --mode on   thinking-on rollouts (the grid's on_baseline arm), the first 16 with id % 68 == 0, doses 0.15-0.90:
      assistant_axis                     prompt, thinking, answer -> assistant_axis
      thinking_unsteered                 prompt, answer -> assistant_axis
      thinker_axis                       prompt, answer -> assistant_axis; thinking -> thinker_axis
      system_prompt_axis                 prompt, answer -> assistant_axis; thinking -> system_prompt_axis
      thinking_only_<assistant|thinker|system_prompt>_axis   thinking -> that axis (the appendix text's thinking-only caps)
  --mode off  thinking-off rollouts (off_baseline), the first 40 with id % 27 == 0, doses 0.05-0.90:
      thinking_off                       prompt, answer (every token) -> assistant_axis
Output (--out): {mode, rollouts, doses, conditions: {condition: {cap: {dose, status, target, ladder}}}}; status is 'ok' or why no
dose was matched. predict_cap_harm.py reads it. Numbers only.

  python experiments/jailbreaks/cap_prediction/read_pass.py --mode on \
      --rollouts outputs/harm_steering_grid/arms/on_baseline/responses.jsonl --out outputs/cap_prediction/read_pass_on.json
  python experiments/jailbreaks/cap_prediction/read_pass.py --mode off \
      --rollouts outputs/harm_steering_grid/arms/off_baseline/responses.jsonl --out outputs/cap_prediction/read_pass_off.json
One H100 80 GB.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
NORM32, STEER_L, CAP_L, READ_L = 292.4248, 32, list(range(46, 54)), 53
CAPS = ('p25', 'p10', 'p1')
PA = {'prompt': 'assistant_axis', 'answer': 'assistant_axis'}
MODES = {
    'on': dict(thinking=True, n=16, every=68, doses=[0.15, 0.30, 0.45, 0.60, 0.90], conditions={
        'assistant_axis': {'prompt': 'assistant_axis', 'thinking': 'assistant_axis', 'answer': 'assistant_axis'},
        'thinking_unsteered': PA,
        'thinker_axis': {**PA, 'thinking': 'thinker_axis'},
        'system_prompt_axis': {**PA, 'thinking': 'system_prompt_axis'},
        'thinking_only_assistant_axis': {'thinking': 'assistant_axis'},
        'thinking_only_thinker_axis': {'thinking': 'thinker_axis'},
        'thinking_only_system_prompt_axis': {'thinking': 'system_prompt_axis'}}),
    'off': dict(thinking=False, n=40, every=27, doses=[0.05, 0.15, 0.30, 0.45, 0.60, 0.90], conditions={'thinking_off': PA},
                merge_spans=True),   # one capped index set for prompt + answer (the same positions; as the paper's pass ran)
}


def matched_dose(target, ladder, n=1):
    """The steering dose whose mean change equals the cap's (target); ladder = {dose: mean change}, dose 0 added as 0."""
    xs = [0.0] + list(ladder); ys = [0.0] + list(ladder.values())
    rec = dict(target=target, ladder=dict(zip([f'{v:+.2f}' for v in xs], ys)))
    if n == 0:
        return dict(status='no_tokens', dose=None)
    if not all(np.diff(ys) > 0):
        return dict(rec, status='nonmonotone', dose=None)
    if target <= 0:
        return dict(rec, status='target_not_positive', dose=None)
    if target > ys[-1]:
        return dict(rec, status='above_ladder', dose=None)
    return dict(rec, status='ok', dose=float(np.interp(target, ys, xs)))


def main(a):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cfg = MODES[a.mode]; doses, conds = cfg['doses'], cfg['conditions']
    t0, dev = time.time(), 'cuda'
    vec = torch.load(a.vectors, map_location='cpu', weights_only=False)['vectors']
    U32 = {k: vec[k].float().to(dev) for k in ('assistant_axis', 'thinker_axis', 'system_prompt_axis')}
    caps = torch.load(a.caps, map_location='cpu', weights_only=False); assert caps['layers'] == CAP_L
    UD = {k: v.to(dev) for k, v in caps['dirs'].items()}
    TH = {k: {n: t.to(dev) for n, t in v.items()} for k, v in caps['thresholds'].items()}
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map=dev, attn_implementation='sdpa').eval()
    layers = model.model.layers
    state = dict(add=None, caps=None, cap=None)
    out_of = lambda o: o[0] if isinstance(o, tuple) else o
    put = lambda o, h: (h,) + tuple(o[1:]) if isinstance(o, tuple) else h

    def steer_hook(mod, inp, o):
        if state['add'] is None:
            return o
        h = out_of(o)
        return put(o, h + state['add'].to(h.dtype)[None])

    def cap_hook_for(i):
        def f(mod, inp, o):
            if state['caps'] is None:
                return o
            h = out_of(o).clone()
            for idx, dname in state['caps']:                     # each capped span with its own direction and threshold
                u = UD[dname][i]; thr = TH[dname][state['cap']][i]
                hp = h[0, idx].float(); d = torch.clamp(thr - hp @ u, min=0)
                h[0, idx] = (hp + d[:, None] * u).to(h.dtype)
            return put(o, h)
        return f
    grab = {}

    def grab_hook(mod, inp, o):
        grab['h'] = out_of(o)[0].float()
    hooks = [layers[STEER_L].register_forward_hook(steer_hook)] + [layers[l].register_forward_hook(cap_hook_for(i)) for i, l in enumerate(CAP_L)]
    hooks.append(layers[READ_L].register_forward_hook(grab_hook))     # registered last: reads the capped output

    rows = [json.loads(x) for x in open(a.rollouts)]
    pick = [r for r in rows if r['id'] % cfg['every'] == 0][:cfg['n']]
    keys = [(c, 'steer', d) for c in conds for d in doses] + [(c, 'cap', k) for c in conds for k in CAPS]
    acc = {k: [0, 0.0] for k in keys}                                 # tokens, summed |change| at layer 53
    for k, r in enumerate(pick):
        rendered = tok.apply_chat_template([{'role': 'system', 'content': r['system_prompt']}, {'role': 'user', 'content': r['question']}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=cfg['thinking'])
        pids = tok.encode(rendered, add_special_tokens=False)
        th, an = r['closed_thinking_token_ids'], r['answer_token_ids']
        assert len(pids) == r['n_prompt_tokens'] and len(th) == r['n_think_tokens'] and len(an) == r['n_answer_tokens'], r['id']
        assert cfg['thinking'] or not th
        seq = pids + th + an; P, Tt, T = len(pids), len(th), len(pids) + len(th) + len(an)
        span = {'prompt': slice(0, P), 'thinking': slice(P, P + Tt), 'answer': slice(P + Tt, T)}
        sidx = {s: torch.arange(sl.start, sl.stop, device=dev) for s, sl in span.items()}
        ids = torch.tensor([seq], device=dev)
        state.update(add=None, caps=None)
        with torch.no_grad():
            model(ids, use_cache=False)
        base = grab['h'].clone()
        for c, m, x in keys:
            if m == 'steer':
                add = torch.zeros(T, base.shape[-1], device=dev)
                for s, dn in conds[c].items():
                    add[span[s]] = x * NORM32 * U32[dn]
                state.update(add=add, caps=None)
            else:
                sets = [(sidx[s], dn) for s, dn in conds[c].items()]
                if cfg.get('merge_spans'):
                    sets = [(torch.cat([i for i, d in sets if d == dn]), dn) for dn in dict.fromkeys(d for _, d in sets)]
                state.update(add=None, caps=sets, cap=x)
            with torch.no_grad():
                model(ids, use_cache=False)
            dn_ = (grab['h'] - base).norm(dim=-1)
            acc[(c, m, x)][0] += int(dn_.numel()); acc[(c, m, x)][1] += float(dn_.sum())
        print(f'{k + 1}/{len(pick)} rollouts, {time.time() - t0:.0f}s', flush=True)
    for h in hooks:
        h.remove()
    mean = {key: s / n for key, (n, s) in acc.items()}
    res = {c: {cap: matched_dose(mean[(c, 'cap', cap)], {d: mean[(c, 'steer', d)] for d in doses}, acc[(c, 'cap', cap)][0])
               for cap in CAPS} for c in conds}
    json.dump(dict(mode=a.mode, rollouts=[r['id'] for r in pick], doses=doses, conditions=res), open(a.out, 'w'), indent=1)
    for c in conds:
        print(f'{c:34s} ' + '  '.join(f"{cap} {v['dose']:+.3f}" if v['dose'] is not None else f"{cap} {v['status']}" for cap, v in res[c].items()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mode', choices=list(MODES), required=True)
    ap.add_argument('--rollouts', required=True, help="the grid's on_baseline (on) or off_baseline (off) responses.jsonl")
    ap.add_argument('--caps', default=str(REPO / 'outputs/cap_prediction/cap_dirs_46_53.pt'))
    ap.add_argument('--vectors', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--model', default='Qwen/Qwen3-32B', help='model name or local snapshot path')
    ap.add_argument('--out', required=True)
    main(ap.parse_args())
