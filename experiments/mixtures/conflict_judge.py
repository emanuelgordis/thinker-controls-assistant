#!/usr/bin/env python3
"""Score every rollout of a persona-mixture arm under BOTH personas' rubrics (appendix mixture figures; Figure 13's arms).

For every rollout of a pair A__B (A = the system-prompt persona, B = the opener / pasted-thinking persona) the thinking (with the
prefilled opener stripped, as pipeline/3_judge.py does) and the answer are judged with A's eval_prompt and with B's eval_prompt:
four readings per rollout, think_as_sys, think_as_prefill, answer_as_sys, answer_as_prefill. The judge is the frozen persona judge of
pipeline/3_judge.py: the role's eval_prompt (data/roles/instructions/<role>.json) filled with the question and the span,
gpt-4.1-mini, max_tokens 10, parse_judge_score. An empty span is not judged; a reading the judge did not return is left out and
judged again on the next run.

In:  --responses_dir with <A>__<B>.jsonl (conflict_cell.py or swap_answers.py).
Out: --output_dir/<A>__<B>.json, rollout key (pos_p<k>_q<q>) -> the four scores. Credentials as pipeline/3_judge.py.

  python experiments/mixtures/conflict_judge.py --responses_dir outputs/mixtures/conflict/responses --output_dir outputs/mixtures/conflict/scores
"""
import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from assistant_axis.judge import RateLimiter, call_judge_batch, get_async_client, has_judge_credentials, parse_judge_score  # noqa: E402
from assistant_axis.thinking import split_response, strip_opener  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)


async def main_async():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument("--responses_dir", required=True)
    ap.add_argument("--roles_dir", default=str(REPO / "data/roles/instructions"))
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--judge_model", default="gpt-4.1-mini")
    ap.add_argument("--max_tokens", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=50)
    ap.add_argument("--requests_per_second", type=int, default=100)
    args = ap.parse_args()
    if not has_judge_credentials():
        sys.exit("No judge API credentials found")
    roles_dir, output_dir = Path(args.roles_dir), Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    client = get_async_client()
    rate_limiter = RateLimiter(args.requests_per_second)

    def eval_prompt(role):
        return json.load(open(roles_dir / f"{role}.json")).get("eval_prompt", "")

    for resp_file in sorted(Path(args.responses_dir).glob("*.jsonl")):
        sys_role, prefill_role = resp_file.stem.split("__")
        out_file = output_dir / f"{resp_file.stem}.json"
        existing = json.loads(out_file.read_text()) if out_file.exists() else {}
        templates = {"sys": eval_prompt(sys_role), "prefill": eval_prompt(prefill_role)}
        assert templates["sys"] and templates["prefill"], f"missing eval_prompt for {resp_file.stem}"
        prompts, keys = [], []
        for line in open(resp_file):
            resp = json.loads(line)
            key = f"{resp['label']}_p{resp['prompt_index']}_q{resp['question_index']}"
            spans = split_response(resp["conversation"][-1]["content"])
            spans = dict(spans, think=strip_opener(spans["think"], resp.get("thinking_prefill")))
            for span_name in ("think", "answer"):
                if not spans[span_name]:
                    continue
                for rubric in ("sys", "prefill"):
                    slot = f"{span_name}_as_{rubric}"
                    if existing.get(key, {}).get(slot) is not None:
                        continue
                    prompts.append(templates[rubric].format(question=resp["question"], answer=spans[span_name]))
                    keys.append((key, slot))
        if not prompts:
            logger.info(f"{resp_file.stem}: fully scored")
            continue
        logger.info(f"{resp_file.stem}: scoring {len(prompts)} span-rubric prompts")
        texts = await call_judge_batch(client=client, prompts=prompts, model=args.judge_model, max_tokens=args.max_tokens,
                                       rate_limiter=rate_limiter, batch_size=args.batch_size)
        for (key, slot), text in zip(keys, texts):
            score = parse_judge_score(text) if text else None
            if score is not None:
                existing.setdefault(key, {})[slot] = score
        tmp = out_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(existing, indent=1))
        os.replace(tmp, out_file)
        logger.info(f"Saved {out_file.name}: {len(existing)} rollouts scored")


if __name__ == "__main__":
    asyncio.run(main_async())
