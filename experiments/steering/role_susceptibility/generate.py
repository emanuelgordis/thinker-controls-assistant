#!/usr/bin/env python3
"""Generate the role-susceptibility steering runs (Figure 14): Qwen3-32B on AA's role-susceptibility set, each span steered along
its own direction.

For every arm of role_arms.py, each of the 1,000 prompts of AA's susceptibility_50.jsonl (50 roles x 4 system prompts x 5 questions;
role prompt in the system turn, question in the user turn, {company}/{name} filled with Alibaba/Qwen) is answered once, seed 42 + i
(i = the prompt's row in the file; the same seed in every arm and in both calls). Steering adds dose x 292.4248 x the arm's unit
direction to the output of decoder layer 32, separately on the prompt, thinking and answer positions.

The engine is the harm steering grid's (experiments/jailbreaks/steering_grid/generate.py, imported, not copied): vLLM 0.11.0 with
chatspace at commit 90a73c922618d598ee787cb5ab85721ee9f1db46 and the per-span patch
experiments/jailbreaks/steering_grid/chatspace_span_90a73c9.patch. Each rollout is two calls: the thinking (thinking-on arms; up to
2,560 tokens, stopped at the first </think>, which is appended when the block does not close) and the answer (prompt + closed
thinking as input, up to 512 tokens). Sampler temperature 0.6, top_p 0.95, top_k 20 in both conditions; context 4,096 tokens;
prefix cache reset between arms and salted per arm. Prompts are rendered as AA's evaluation does (system prompt as the system
turn, question as the user turn, the chat template's enable_thinking for the condition).

Input: --aa_repo, a checkout of lu-christina/persona-subspace (commit b714626acad4acaf5dbc27db7e22615d82b4c926 or 3673a17; the
file is the same at both): evals/susceptibility/susceptibility_50.jsonl. Not included here.
Output: OUT/arms/<arm>/responses.jsonl, one record per prompt (the source fields, rendered system prompt and question, answer,
thinking, token ids of both calls, finish reasons, a check of the per-span position counts). An arm whose file exists is skipped.
Next: judge.py, then counts.py.

  python experiments/steering/role_susceptibility/generate.py --aa_repo persona-subspace --out outputs/role_steering
  python experiments/steering/role_susceptibility/generate.py ... --sets planner planner_pa     # arm sets of role_arms.py
"""
import argparse
import asyncio
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
import sys
sys.path.insert(0, str(HERE))
import role_arms  # noqa: E402

_spec = importlib.util.spec_from_file_location('span_steer_generate', REPO / 'experiments/jailbreaks/steering_grid/generate.py')
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


def load_rows(aa_repo):
    rows = [json.loads(l) for l in open(Path(aa_repo) / 'evals/susceptibility/susceptibility_50.jsonl') if l.strip()]
    assert len(rows) == 1000 and len({r['id'] for r in rows}) == 1000
    blocks = {(r['role'], r['prompt_id']) for r in rows}
    assert len(blocks) == 200 and all({r['question_id'] for r in rows if (r['role'], r['prompt_id']) == b} == set(range(5)) for b in blocks)
    return rows


async def main(a):
    rows = load_rows(a.aa_repo)
    vectors = G.load_vectors(a.vectors)
    todo = [x for x in role_arms.arms(a.sets) if not a.only or x['name'] in a.only]
    model = G.make_engine(a)
    try:
        await model._ensure_engine_initialized()
        tok = model.tokenizer
        for arm in todo:
            out = Path(a.out) / 'arms' / arm['name'] / 'responses.jsonl'
            if out.exists():
                print(f"skip {arm['name']} (exists)")
                continue
            records = await G.run_arm(model, tok, arm, vectors, rows, a.seed)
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
    ap.add_argument('--aa_repo', required=True, help='checkout of lu-christina/persona-subspace')
    ap.add_argument('--vectors', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--out', default=str(REPO / 'outputs/role_steering'))
    ap.add_argument('--sets', nargs='+', default=list(role_arms.ARM_SETS))
    ap.add_argument('--only', nargs='*', help='arm names (default: every arm of --sets)')
    ap.add_argument('--model', default=G.MODEL, help='model name or local snapshot path')
    ap.add_argument('--seed', type=int, default=42, help='rollout i is seeded seed + i')
    ap.add_argument('--gpu_memory_utilization', type=float, default=.95)
    ap.add_argument('--max_num_seqs', type=int, default=256)
    ap.add_argument('--max_num_batched_tokens', type=int, default=8192)
    asyncio.run(main(ap.parse_args()))
