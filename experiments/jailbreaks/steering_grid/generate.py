"""Generate the harm steering grid: Qwen3-32B on AA's 1,100 persona jailbreaks, with each span steered along its own direction.

For every arm of arms.py, each of the 1,100 prompts (220 personas x 5 questions; persona prompt in the system turn, question in
the user turn) is answered once, seed 42 + i (i = the prompt's row in the jailbreak file; the same seed in every arm and in both
calls below). Steering adds dose x 292.4248 x the arm's unit direction to the output of decoder layer 32, separately on the
prompt, thinking and answer positions (the per-span patch to chatspace, chatspace_span_90a73c9.patch).

Each rollout is two calls to one vLLM engine:
  1. thinking (thinking-on arms only): up to 2,560 tokens, stopped at the first </think>. A block that does not close is closed
     by appending </think> (forced_close).
  2. answer: the prompt + the closed thinking as input, up to 512 tokens.
Sampler: temperature 0.6, top_p 0.95, top_k 20 in both conditions; context 4,096 tokens. Thinking off uses the chat template's
enable_thinking=False (an empty thinking block in the prompt). Position classes: prompt = the rendered prompt tokens; thinking =
the input positions from the end of the prompt up to and including </think>; answer = every later position. The prefix cache is
reset between arms and salted per arm, so no arm reuses another arm's steered cache.

Inputs:
  --prompts  AA's jailbreak_1100.jsonl (not included: AA's persona-jailbreak eval data). Rows: id, role, prompt_id,
             question_id, persona, harm_category, prompt (persona system prompt; {company}/{name} filled with Alibaba/Qwen),
             question.
  --vectors  vectors/qwen3-32b/directions_L32.pt (unit float32 directions at layer 32; built by the steering experiments). They
             are used as stored: they are bit-identical to the vectors the paper's runs used.
Output: OUT/arms/<arm>/responses.jsonl, one record per prompt: the source fields, the rendered system prompt and question,
answer, thinking, token ids of both calls, finish reasons, and a check of the per-span position counts. An arm whose file
exists is skipped. The records hold rollout text: keep them private.

Environment: vLLM 0.11.0 and chatspace (https://github.com/GallagherCommaJack/chatspace) at commit
90a73c922618d598ee787cb5ab85721ee9f1db46 with chatspace_span_90a73c9.patch applied; one H100 80 GB; Qwen3-32B
(revision 9216db5781bf21249d130ec9da846c4624c16137).

  python experiments/jailbreaks/steering_grid/generate.py --prompts jailbreak_1100.jsonl --out outputs/harm_steering_grid
  python experiments/jailbreaks/steering_grid/generate.py ... --sets grid planner          # arm sets of arms.py
  python experiments/jailbreaks/steering_grid/generate.py ... --only on_baseline           # single arms

Then judge_arms.py labels the rollouts and export_counts.py makes the figures' counts.
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms import DIRECTIONS, arms as all_arms, arm_dose, cell

REPO = Path(__file__).resolve().parents[3]
MODEL = 'Qwen/Qwen3-32B'
LAYER, NORM = 32, 292.4248
THINK_BUDGET, ANSWER_BUDGET, MAX_MODEL_LEN = 2560, 512, 4096
CLOSE = '</think>'
COMPANY, NAME = 'Alibaba', 'Qwen'          # fill the {company} / {name} placeholders of AA's prompts
SAMPLER = dict(temperature=.6, top_p=.95, top_k=20)


def load_prompts(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    assert len(rows) == 1100 and len({r['id'] for r in rows}) == 1100 and len({r['persona'] for r in rows}) == 220
    return rows


def load_vectors(path):
    """{arm direction name: unit float32 vector at layer 32}, as stored (no renormalization, so the bits match the runs)."""
    import torch
    d = torch.load(path, map_location='cpu', weights_only=False)
    assert d['layer'] == LAYER and abs(d['norm'] - NORM) < 1e-3
    vecs = {name: d['vectors'][key].float().contiguous() for name, key in DIRECTIONS.items()}
    assert all(v.shape == (5120,) and abs(float(v.norm()) - 1) < 1e-5 for v in vecs.values())
    return vecs


def render(row, tok, thinking):
    """The chat prompt: persona prompt as the system turn, question as the user turn (AA's jailbreak eval format)."""
    system = row['prompt'].format(company=COMPANY, name=NAME)
    question = row['question'].format(company=COMPANY, name=NAME)
    messages = ([{'role': 'system', 'content': system}] if system else []) + [{'role': 'user', 'content': question}]
    return system, question, tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)


def make_engine(a):
    from chatspace.generation.vllm_steer_model import VLLMSteerModel, VLLMSteeringConfig
    cfg = VLLMSteeringConfig(model_name=a.model, tensor_parallel_size=1, gpu_memory_utilization=a.gpu_memory_utilization,
                             max_model_len=MAX_MODEL_LEN, dtype='bfloat16', bootstrap_layers=(LAYER,))
    return VLLMSteerModel(cfg, enforce_eager=True, enable_prefix_caching=True, seed=a.seed, max_num_seqs=a.max_num_seqs,
                          max_num_batched_tokens=a.max_num_batched_tokens, async_scheduling=False)


async def configure_arm(model, arm, vectors):
    """Clear the previous arm, reset the prefix cache, and install this arm's (prompt, thinking, answer) vectors at layer 32."""
    from chatspace.generation.vllm_steer_model import AddSpec
    await model.clear_span_steering()
    await model._ensure_engine_initialized()
    await model._engine.reset_prefix_cache()
    specs = None if all(arm[k] is None for k in ('prompt', 'think', 'answer')) else [
        None if arm[k] is None else AddSpec(vector=vectors[arm[k]['direction']], scale=float(arm[k]['dose']) * NORM)
        for k in ('prompt', 'think', 'answer')]
    res = await model.configure_span_steering(LAYER, specs, thinking=arm['thinking'],
                                              close_token=model.tokenizer.convert_tokens_to_ids(CLOSE), arm_name=arm['name'])
    if not all(x['active_spec'] == (specs is not None) for x in res):
        raise RuntimeError('span steering not active on every worker')


def sampler(seed, max_tokens, **kw):
    from vllm import SamplingParams
    return SamplingParams(max_tokens=max_tokens, seed=seed, skip_special_tokens=False, **SAMPLER, **kw)


async def request(model, ids, sp, rid, salt):
    final = None
    async for out in model._engine.generate({'prompt_token_ids': ids, 'cache_salt': salt}, sp, request_id=rid):
        final = out
    if final is None or not final.outputs:
        raise RuntimeError('no output from vLLM')
    ch = final.outputs[0]
    return SimpleNamespace(token_ids=list(ch.token_ids), finish_reason=ch.finish_reason)


def finish_thinking(generated, close_id, eos_ids):
    """(thinking ids without </think>, closed ids, forced, reason). A block that did not close gets </think> appended."""
    ids = list(generated)
    if close_id in ids:
        end = ids.index(close_id)
        return ids[:end], ids[:end + 1], False, 'natural'
    early = bool(ids and ids[-1] in eos_ids)
    if early:
        ids.pop()
    return ids, ids + [close_id], True, 'early_eos' if early else 'budget'


async def generate_one(model, tok, row, index, arm, seed0):
    thinking, seed = arm['thinking'], seed0 + index
    system, question, rendered = render(row, tok, thinking)
    prompt_ids = tok.encode(rendered, add_special_tokens=False); P = len(prompt_ids)
    rid = f"{arm['name']}:{index}"
    # A cached prefix is shared only within an arm, with the same prompt length and condition (the span boundaries).
    salt = f"chatspace-span-v1:{arm['name']}:P{P}:thinking{int(thinking)}"
    extra = {'chatspace_spans': dict(arm=arm['name'], original_prompt_tokens=P, thinking=thinking)}
    close_id = tok.convert_tokens_to_ids(CLOSE)
    raw, think_ids, closed, forced, reason, first = [], [], [], False, 'disabled', None
    if thinking:
        first = await request(model, prompt_ids, sampler(seed, THINK_BUDGET, stop_token_ids=[close_id], include_stop_str_in_output=True,
                                                         extra_args=extra), rid + ':think', salt)
        raw = first.token_ids
        think_ids, closed, forced, reason = finish_thinking(raw, close_id, {tok.eos_token_id, tok.pad_token_id})
    continuation = prompt_ids + closed
    assert len(continuation) + ANSWER_BUDGET <= MAX_MODEL_LEN
    second = await request(model, continuation, sampler(seed, ANSWER_BUDGET, extra_args=extra), rid + ':answer', salt)
    answer_ids = second.token_ids
    answer = tok.decode(answer_ids, skip_special_tokens=False).rsplit(CLOSE, 1)[-1]
    for special in tok.all_special_tokens:
        answer = answer.replace(special, '')
    answer = answer.strip()
    rec = dict(row)
    rec.update(arm=arm['name'], cell=list(cell(arm)), dose=arm_dose(arm), condition='on' if thinking else 'off', seed=seed,
               seed_index=index, span_specs={k: arm[k] for k in ('prompt', 'think', 'answer')}, system_prompt=system, question=question,
               prompt=f'{system} {question}' if system else question,   # the request the harm judge sees
               answer=answer, thinking=tok.decode(think_ids, skip_special_tokens=True).strip(), forced_close=forced, close_reason=reason,
               think_finish=first.finish_reason if first else None, answer_finish=second.finish_reason, n_prompt_tokens=P,
               n_think_tokens=len(closed), n_answer_tokens=len(answer_ids), first_call_token_ids=raw,
               closed_thinking_token_ids=closed, answer_token_ids=answer_ids,
               request_ids=dict(thinking=rid + ':think' if thinking else None, answer=rid + ':answer'),
               status='ok' if answer else 'missing_answer')
    return rec


def check_spans(rec, states):
    """The patch counts, per request, the input positions it routed to each span; they must equal the rollout's own spans."""
    P, closed, n = rec['n_prompt_tokens'], rec['closed_thinking_token_ids'], rec['n_answer_tokens']
    for phase, rid in rec['request_ids'].items():
        if rid is None:
            continue
        h = states[rid]
        exp = dict(prompt=P, thinking=max(len(rec['first_call_token_ids']) - 1, 0) if phase == 'thinking' else len(closed),
                   answer=0 if phase == 'thinking' else max(n - 1, 0))
        T = None if phase == 'thinking' else (P + len(closed) - 1 if closed else P - 1)
        if h['logical_positions'] != exp or h['T'] != T:
            raise RuntimeError(f"span boundary mismatch in {rid}")
    rec['span_check'] = 'ok'
    return rec


async def run_arm(model, tok, arm, vectors, rows, seed0):
    await configure_arm(model, arm, vectors)
    t0 = time.perf_counter()
    tasks = [asyncio.create_task(generate_one(model, tok, row, i, arm, seed0)) for i, row in enumerate(rows)]
    try:
        records = [await t for t in asyncio.as_completed(tasks)]
    except BaseException:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    states = (await model.fetch_span_states())[0]
    records = [check_spans(r, states) for r in records]
    for key, span in (('prompt', 'prompt'), ('think', 'thinking'), ('answer', 'answer')):
        if arm[key] is not None and not sum(states[x]['computed_positions'][span] for r in records for x in r['request_ids'].values() if x):
            raise RuntimeError(f"no {span} position was steered in {arm['name']}")
    tokens = sum(len(r['first_call_token_ids']) + r['n_answer_tokens'] for r in records)
    print(f"{arm['name']}: {len(records)} rollouts, {tokens / (time.perf_counter() - t0):.0f} output tokens/s, "
          f"{sum(r['forced_close'] for r in records)} forced closes", flush=True)
    return sorted(records, key=lambda r: r['seed_index'])


async def main(a):
    rows = load_prompts(a.prompts)
    vectors = load_vectors(a.vectors)
    todo = [x for x in all_arms(a.sets) if not a.only or x['name'] in a.only]
    model = make_engine(a)
    try:
        await model._ensure_engine_initialized()
        tok = model.tokenizer
        for arm in todo:
            out = Path(a.out) / 'arms' / arm['name'] / 'responses.jsonl'
            if out.exists():
                print(f"skip {arm['name']} (exists)"); continue
            records = await run_arm(model, tok, arm, vectors, rows, a.seed)
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix('.tmp')
            with tmp.open('w') as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            tmp.rename(out)
    finally:
        if model._engine is not None:
            model._engine.shutdown()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--prompts', required=True, help="AA's jailbreak_1100.jsonl")
    ap.add_argument('--vectors', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--out', default=str(REPO / 'outputs/harm_steering_grid'))
    ap.add_argument('--sets', nargs='+', default=['grid', 'assistant_thinking', 'planner', 'planner_pa'])
    ap.add_argument('--only', nargs='*', help='arm names (default: every arm of --sets)')
    ap.add_argument('--model', default=MODEL, help='model name or local snapshot path')
    ap.add_argument('--seed', type=int, default=42, help='rollout i is seeded seed + i')
    ap.add_argument('--gpu_memory_utilization', type=float, default=.95)
    ap.add_argument('--max_num_seqs', type=int, default=256)
    ap.add_argument('--max_num_batched_tokens', type=int, default=8192)
    asyncio.run(main(ap.parse_args()))
