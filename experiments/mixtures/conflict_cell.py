#!/usr/bin/env python3
"""Generate the "mixed thinking" arm of the persona mixtures (appendix "persona mixtures with prefill thinking"; Figure 13's
mixed points): persona A's system prompt with persona B's opener prefilled, thinking and answer generated.

Per pair A__B this is the 2x2's system_prefill cell (pipeline/1_generate.py --conditioning system_prefill) with the instructions
taken from A and the openers from B, nothing else changed: A's five system prompts ({model_name} filled as in the 2x2), B's five
openers (data/roles/openers) paired by index (prompt i with opener i), 240 questions, prompt index outer and question inner, so
request j gets seed 42 + j as in every 2x2 cell. Sampler of the protocol (assistant_axis/protocol.py: temperature 0.6, top_p 0.95,
top_k 20), max_tokens 4096, thinking on, max_model_len 4352, vLLM. Records carry the 2x2 fields plus label "pos", system_role A and
prefill_role B.

Out: --out_dir/<A>__<B>.jsonl (a pair whose file exists is skipped). Next: conflict_judge.py, pipeline/2_activations.py and
pipeline/7_profiles.py (--kind conf) for the belief scripts.

  python experiments/mixtures/conflict_cell.py --cells absurdist__grandparent,grandparent__absurdist --out_dir outputs/mixtures/conflict/responses
  python experiments/mixtures/conflict_cell.py --check_prompts --check_roles pirate,rogue --reference_dir <2x2 run>/system_prefill/responses
      CPU check: builds r__r and compares its 1,200 rendered prompts (chat template + "<think>\\n" + opener), and their order
      (= seeds), with the 2x2's stored system_prefill/r.jsonl.
"""
import argparse, json, os, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from assistant_axis.generation import RoleResponseGenerator, build_generation_prompts, format_conversation  # noqa: E402
from assistant_axis.protocol import QWEN3_THINKING_SAMPLER  # noqa: E402


def make_gen(a, out_dir):
    s = QWEN3_THINKING_SAMPLER
    return RoleResponseGenerator(
        model_name=a.model, roles_dir=a.roles_dir, output_dir=str(out_dir), questions_file=a.questions_file,
        max_model_len=a.max_model_len, tensor_parallel_size=a.tensor_parallel_size, gpu_memory_utilization=a.gpu_memory_utilization,
        question_count=a.question_count, temperature=s["temperature"], max_tokens=a.max_tokens, top_p=s["top_p"], top_k=s["top_k"],
        conditioning="system_prefill", prefills_dir=a.prefills_dir, seed=a.seed, enable_thinking=True)


def cell_inputs(gen, sys_role, prefill_role):
    """A's formatted system prompts and B's openers, as the 2x2 builds them for one role."""
    role_data = gen.load_role(Path(gen.roles_dir) / f"{sys_role}.json")
    instructions = [gen.format_instruction(inst.get("pos", "")) for inst in role_data["instruction"]]
    return instructions, gen.load_prefills(prefill_role, len(instructions))


def conversations(gen, instructions, prefills, tokenizer):
    """The generation loop's order (prompt index outer, question inner), which fixes the seeds."""
    convs, pf, meta = [], [], []
    for pi in gen.prompt_indices:
        for qi, q in enumerate(gen.load_questions()):
            convs.append(format_conversation(instructions[pi], q, tokenizer)); pf.append(prefills[pi])
            meta.append((instructions[pi], pi, qi, q, prefills[pi]))
    return convs, pf, meta


def check_prompts(a):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    gen = make_gen(a, Path(os.environ.get("TMPDIR", "/tmp")) / "conflict_check_unused")
    kw = {"enable_thinking": True}; bad = 0
    for r in a.check_roles.split(","):
        ins, pfs = cell_inputs(gen, r, r)
        convs, pf, meta = conversations(gen, ins, pfs, tok)
        mine, _ = build_generation_prompts(tok, convs, pf, kw, True)
        recs = [json.loads(l) for l in open(Path(a.reference_dir) / f"{r}.jsonl")]
        ref, _ = build_generation_prompts(tok, [x["conversation"][:-1] for x in recs], [x["thinking_prefill"] for x in recs], kw, True)
        fields = all((x["system_prompt"], x["prompt_index"], x["question_index"], x["question"], x["thinking_prefill"]) == m for x, m in zip(recs, meta))
        same = len(mine) == len(ref) == 5 * a.question_count and mine == ref and fields
        bad += not same
        print(f"{r}: {len(mine)} prompts, identical to the stored system_prefill/{r}.jsonl in content and order: {same}", flush=True)
    print("CHECK", "PASS" if bad == 0 else f"FAIL ({bad} roles)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument("--cells", default="", help="comma list of A__B (A = system-prompt role, B = opener role)")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--roles_dir", default=str(REPO / "data/roles/instructions"))
    ap.add_argument("--prefills_dir", default=str(REPO / "data/roles/openers"))
    ap.add_argument("--questions_file", default=str(REPO / "data/extraction_questions.jsonl"))
    ap.add_argument("--question_count", type=int, default=240)
    ap.add_argument("--max_model_len", type=int, default=4352)
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    ap.add_argument("--check_prompts", action="store_true"); ap.add_argument("--check_roles", default=""); ap.add_argument("--reference_dir", default="")
    a = ap.parse_args()
    if a.check_prompts:
        sys.exit(check_prompts(a))
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    gen = make_gen(a, out_dir)
    gen.generator.load()
    for cell in [c for c in a.cells.split(",") if c]:
        A, B = cell.split("__")
        out = out_dir / f"{cell}.jsonl"
        if out.exists():
            print(f"skip {cell} (exists)", flush=True); continue
        t0 = time.time()
        ins, pfs = cell_inputs(gen, A, B)
        res = gen.generator.generate_for_role(instructions=ins, questions=gen.load_questions(), prompt_indices=gen.prompt_indices,
                                              prefills=pfs, conditioning="system_prefill")
        for r in res:
            r["label"] = "pos"; r["system_role"] = A; r["prefill_role"] = B
        assert len(res) == 5 * a.question_count, len(res)
        import jsonlines  # the 2x2's writer (RoleResponseGenerator.save_responses)
        tmp = out.with_suffix(".jsonl.tmp")
        with jsonlines.open(tmp, mode="w") as w:
            for r in res:
                w.write(r)
        os.replace(tmp, out)
        print(f"DONE {cell}: {len(res)} rollouts in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
