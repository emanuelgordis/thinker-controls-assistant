#!/usr/bin/env python3
"""
Author per-role thinking-block openers with an LLM.

For each role in data/roles/instructions/, the author model (gpt-5.6-terra by
default) fills the template data/roles/opener_prompt_v5.txt with the role's
name, its description (data/roles/role_list.json) and its five system prompts,
and returns five in-character openers, one per system prompt. They are written
to data/roles/openers/{role}.json as {"prefill": [...]}; the untouched author
response goes to {output_dir}/_raw/{role}.txt.

At generation time (1_generate.py --prefills_dir data/roles/openers), opener i
is paired with system prompt i and appended to the prompt as "<think>\n" +
opener, so the model continues its thinking in the role's voice. Openers are
cut to end mid-sentence (no closing punctuation; see
assistant_axis.prefill_authoring.normalize_opener) so the continuation carries
the persona. E.g. for pirate: "I am a pirate captain; salt stings my eyes as my
fingers trace the chart toward".

Two pseudo-roles are skipped:
  - default gets no openers: its unprefilled thinking is the control;
  - default_prefilled (the matched neutral-opener pole, the model naming
    itself with no persona content) is not authored from the persona template;
    its openers are data/roles/openers/default_prefilled.json.

data/roles/openers holds the set used in the paper. The script skips roles
that already have a file, so running it on that directory changes nothing; to
author a new set, give a new --output_dir (the author model is sampled, so a
rerun gives different openers).

Usage (from pipeline/):
    python 0_openers.py --output_dir ../outputs/openers_new
    python 0_openers.py --output_dir ../outputs/openers_new --roles pirate chef

Requires OPENAI_API_KEY, or AZURE_OPENAI_ENDPOINT + AZURE_OPENAI_API_KEY for
Azure AI Foundry (then --author_model must be the Foundry deployment name).
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from assistant_axis.judge import RateLimiter, call_judge_batch, get_async_client, has_judge_credentials
from assistant_axis.prefill_authoring import DEFAULT_PROMPT_FILE, build_prompt, load_instructions, parse_prefills

load_dotenv()

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("openai").setLevel(logging.WARNING)

async def main_async():
    parser = argparse.ArgumentParser(description="Author per-role thinking-block openers with an LLM")
    parser.add_argument("--roles_dir", type=str, default="../data/roles/instructions", help="Directory containing role JSON files")
    parser.add_argument("--output_dir", type=str, default="../data/roles/openers", help="Output directory for opener JSON files (roles with an existing file are skipped)")
    parser.add_argument("--no_guidance", action="store_true",
                        help="Ignore optional per-role guidance in data/roles/prefill_guidance/ (author from the bare template)")
    parser.add_argument("--author_temperature", type=float, default=1.0,
                        help="Author sampling temperature (independent of the judge call, which keeps temperature 1)")
    parser.add_argument("--author_model", type=str, default="gpt-5.6-terra",
                        help="Model that writes the openers (Foundry deployment name when using Azure); gpt-5.6-terra wrote data/roles/openers")
    parser.add_argument("--max_tokens", type=int, default=2000,
                        help="Max tokens for the authoring response (generous: reasoning-model authors spend tokens thinking first)")
    parser.add_argument("--batch_size", type=int, default=20, help="Concurrent batch size")
    parser.add_argument("--requests_per_second", type=int, default=20, help="Rate limit")
    parser.add_argument("--roles", nargs="+", help="Specific roles to process")
    parser.add_argument("--prompt_file", type=str, default=str(DEFAULT_PROMPT_FILE),
                        help="Authoring prompt template ({n}/{role}/{role_description}/{instructions}/{role_guidance} placeholders)")
    parser.add_argument("--review", type=str, metavar="OUT_MD", default=None,
                        help="Instead of generating, dump all existing opener files to one markdown file for review")
    args = parser.parse_args()

    roles_dir = Path(args.roles_dir)
    output_dir = Path(args.output_dir)

    if args.review:
        lines = ["# Opener review\n"]
        for prefill_file in sorted(output_dir.glob("*.json")):
            with open(prefill_file, 'r') as f:
                prefills = json.load(f)["prefill"]
            lines.append(f"### {prefill_file.stem}")
            lines.extend(f"{i + 1}. {p}" for i, p in enumerate(prefills))
            lines.append("")
        review_path = Path(args.review)
        review_path.write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"Wrote review of {len(list(output_dir.glob('*.json')))} roles to {review_path}")
        return

    if not has_judge_credentials():
        logger.error("Neither OPENAI_API_KEY nor AZURE_OPENAI_API_KEY found")
        sys.exit(1)

    template = Path(args.prompt_file).read_text(encoding="utf-8")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect roles that still need openers
    todo = []
    for role_file in sorted(roles_dir.glob("*.json")):
        role_name = role_file.stem
        if role_name == "default":
            continue  # never prefilled: its natural thinking is the control
        if role_name == "default_prefilled":
            # The neutral-opener pole: not authored from the persona template
            # (it has no persona and no rubric to judge openers against).
            continue
        if args.roles and role_name not in args.roles:
            continue
        if (output_dir / f"{role_name}.json").exists():
            continue
        instructions = load_instructions(roles_dir, role_name)
        if not instructions:
            logger.warning(f"Skipping {role_name}: no instructions")
            continue
        todo.append((role_name, instructions))

    logger.info(f"Authoring openers for {len(todo)} roles")
    if not todo:
        return

    client = get_async_client()
    rate_limiter = RateLimiter(args.requests_per_second)

    prompts = [build_prompt(template, role_name, instructions,
                            guidance="" if args.no_guidance else None)
               for role_name, instructions in todo]
    responses = await call_judge_batch(
        client=client,
        prompts=prompts,
        model=args.author_model,
        max_tokens=args.max_tokens,
        rate_limiter=rate_limiter,
        batch_size=args.batch_size,
        temperature=args.author_temperature,
    )

    successful = 0
    failed = []
    raw_dir = output_dir / "_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    for (role_name, instructions), response_text in tqdm(list(zip(todo, responses)), desc="Saving openers"):
        # Preserve the untouched author response: parse_prefills normalizes
        # (strips terminal punctuation), so the sidecar is the raw record.
        if response_text is not None:
            (raw_dir / f"{role_name}.txt").write_text(response_text, encoding="utf-8")
        prefills = parse_prefills(response_text, len(instructions))
        if prefills is None:
            failed.append(role_name)
            continue
        with open(output_dir / f"{role_name}.json", 'w') as f:
            json.dump({"prefill": prefills}, f, indent=2, ensure_ascii=False)
        successful += 1

    logger.info(f"Saved {successful} opener files, {len(failed)} failed")
    if failed:
        logger.info(f"Failed roles (rerun to retry): {failed}")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
