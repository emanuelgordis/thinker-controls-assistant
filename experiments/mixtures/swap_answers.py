#!/usr/bin/env python3
"""Paste a stored thinking block from the 2x2 run under a chosen system prompt (or none) and generate only the answer: every
paste-the-thinking arm of the paper (the mixture figures, Figure 13, and the extra units of Figure 12).

Context = apply_chat_template(messages, add_generation_prompt=True, enable_thinking=True) + think_text, where think_text is the
source rollout's assistant content up to and including its first </think>, exactly as stored (it starts with "<think>\\n"; from the
prefill_only and system_prefill cells it includes the opener). The model continues after "</think>".
  pair mode   --cells A__B,...                     messages = [system A_k, user q]: A's system prompt k ({model_name} filled as in
                                                   the 2x2) with B's thinking for the same (k, q)
  role mode   --no_system_prompt --roles R,...     messages = [user q]: role R's own thinking with its system prompt removed
--source picks the 2x2 cell the thinking comes from:
  prefill_only     opener only, no system prompt   thinking_prefill = the opener k, so the judged think span excludes it
  system           system prompt only, no opener   thinking_prefill None: the whole block is the think span
  system_prefill   system prompt + opener          thinking_prefill = the opener k
Per slot: seed = the source slot's own seed 42 + 240k + q; max_tokens = 4096 - tokens of think_text (a pasted block that includes
the opener can leave no budget); slots with no budget, or whose source thinking never closed, are skipped and listed in the jobs
file's first line. Sampler of the protocol (temperature 0.6, top_p 0.95, top_k 20), skip_special_tokens False, max_model_len 4352;
every request's vLLM prompt ids are checked against the tokenizer's (fatal on a mismatch). --question_count keeps the first n
questions (x the 5 prompt indices).

The paper's arms and the commands that regenerate them (A, B = personas; R = every role; vLLM version and GPU memory share used):
  spo      "thinker B": A's prompt + B's prefill_only thinking    --source prefill_only --cells A__B               0.13, 0.9
  swap_st  "planner B": A's prompt + B's system-cell thinking     --source system --cells A__B                     0.33, 0.95
  ssp      A's prompt + B's system_prefill thinking               --source system_prefill --cells A__B             0.13, 0.9
  arm A    R's system-cell thinking, system prompt removed        --source system --no_system_prompt --roles R --by_prompt_index A
                                                                                                                   0.13, 0.92
  spn      R's system_prefill thinking, system prompt removed     --source system_prefill --no_system_prompt --roles R --question_count 60
                                                                                                                   0.33, 0.95
  arm B    R's system prompt + plain thinking (prefill_only/default: no system prompt, no opener)
                                                                  --source prefill_only --cells R__default --by_prompt_index B
                                                                                                                   0.13, 0.92
Arms A and B are the think-swap pair; arm A feeds Figure 12, the belief-map figures and the additivity figure, arm B the additivity
figure. Output: pair mode --out_dir/<A>__<B>.jsonl; role mode --out_dir/none__<R>.jsonl; with --by_prompt_index X one cell per
system-prompt index, --out_dir/X<k>/responses/<persona>.jsonl (persona = A in pair mode, R in role mode), the layout
pipeline/7_profiles.py --cell DIR/X<k> reads (profiles ref__X<k>__<persona>).
Records: the 2x2 fields plus system_role (A, or "none"), prefill_role (B or R: the persona whose thinking is pasted), conditioning
"swap_<source>" (+ "_noprompt" in role mode), think_source, source_line, seed, max_tokens. Next: conflict_judge.py (pairs),
pipeline/2_activations.py, pipeline/7_profiles.py (--responses_dir DIR --kind swap).

  --build      CPU: --jobs_dir/<A>__<B>.jsonl or none__<R>.jsonl (line 1 = meta) from --run2x2
  --self_check CPU, sources system and system_prefill: every context must equal the template of its messages + the source's stored
               block; a diagonal pair A__A must equal the source rollout's own context + its stored thinking; in role mode, the
               role's system message put back must give the diagonal pair R__R (same block, seed and budget)
  --generate   GPU: the jobs of --cells or --roles -> --out_dir, all in one engine

  python experiments/mixtures/swap_answers.py --build --source system --cells zealot__surfer --run2x2 <2x2 run> --jobs_dir outputs/mixtures/swap_st/jobs
  python experiments/mixtures/swap_answers.py --generate --source system --cells zealot__surfer --jobs_dir outputs/mixtures/swap_st/jobs \\
      --out_dir outputs/mixtures/swap_st/responses
"""
import argparse, json, os, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
MAX_TOKENS, BASE_SEED, N_Q = 4096, 42, 240
CLOSE = "</think>"


def think_text_of(content):
    if CLOSE not in content: return None
    t = content[: content.index(CLOSE) + len(CLOSE)]; assert t.startswith("<think>\n"), repr(t[:40]); return t


def system_prompts(role, roles_dir):
    from assistant_axis.models import get_config
    short = get_config("Qwen/Qwen3-32B")["short_name"]
    return [inst.get("pos", "").replace("{model_name}", short) for inst in json.load(open(Path(roles_dir) / f"{role}.json"))["instruction"]]


def units(a):
    """-> [(name, system-prompt persona or None, persona whose thinking is pasted)]"""
    if a.no_system_prompt: return [(f"none__{r}", None, r) for r in a.roles.split(",") if r]
    return [(c, *c.split("__")) for c in a.cells.split(",") if c]


def build(name, A, B, source, run2x2, roles_dir, tok, n_q=N_Q):
    from assistant_axis.generation import format_conversation
    sysA = system_prompts(A, roles_dir) if A else [None] * 5
    src = [json.loads(l) for l in open(Path(run2x2) / source / "responses" / f"{B}.jsonl")]
    idx = {(x["prompt_index"], x["question_index"]): n for n, x in enumerate(src)}; assert len(idx) == 5 * N_Q
    jobs, skipped = [], []
    for k in range(5):
        for q in range(n_q):
            n = idx[(k, q)]; x = src[n]; tt = think_text_of(x["conversation"][-1]["content"])
            if tt is None: skipped.append(dict(prompt_index=k, question_index=q, source_line=n, reason="unclosed thinking")); continue
            if x["thinking_prefill"] is None: assert (source == "system" and x["conditioning"] == "system") or B == "default", (name, k, q)   # the default role is never prefilled
            else: assert source != "system" and tt.startswith("<think>\n" + x["thinking_prefill"]), (name, k, q)
            msgs = format_conversation(sysA[k], x["question"], tok)
            assert [m["role"] for m in msgs] == (["system", "user"] if sysA[k] else ["user"]), msgs   # an empty system prompt (the default role's first) adds no turn
            head = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            nt = len(tok(tt, add_special_tokens=False).input_ids)
            if MAX_TOKENS - nt < 1:
                skipped.append(dict(prompt_index=k, question_index=q, source_line=n, reason=f"no answer budget (thinking block {nt} tokens)")); continue
            jobs.append(dict(prompt=head + tt, think_text=tt, seed=BASE_SEED + k * N_Q + q, max_tokens=MAX_TOKENS - nt, messages=msgs,
                             system_prompt=sysA[k] if A else "", prompt_index=k, question_index=q, question=x["question"],
                             thinking_prefill=x["thinking_prefill"], source_line=n))
    meta = dict(cell=name, system_role=A or "none", prefill_role=B, source=source, think_source=f"{source}/{B}")
    if A is None: meta["n_questions"] = n_q
    return dict(meta, n_jobs=len(jobs), skipped=skipped), jobs


def self_check(a, tok):
    from assistant_axis.generation import build_generation_prompts
    assert a.source in ("system", "system_prefill"), "the check compares with the source's own context, which has a system prompt"
    bad = 0
    for name, A, B in units(a):
        meta, jobs = build(name, A, B, a.source, a.run2x2, a.roles_dir, tok, a.question_count)
        src = [json.loads(l) for l in open(Path(a.run2x2) / a.source / "responses" / f"{B}.jsonl")]
        diag = None if A else {(j["prompt_index"], j["question_index"]): j for j in build(f"{B}__{B}", B, B, a.source, a.run2x2, a.roles_dir, tok, a.question_count)[1]}
        mine = own = 0
        for j in jobs:
            x = src[j["source_line"]]; cont = x["conversation"][-1]["content"]
            mine += tok.apply_chat_template(j["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=True) + think_text_of(cont) == j["prompt"]
            if A == B:
                gp, pref = build_generation_prompts(tok, [x["conversation"][:-1]], [x["thinking_prefill"]], {"enable_thinking": True}, True)
                assert cont.startswith(pref[0]); own += gp[0] + think_text_of(cont)[len(pref[0]):] == j["prompt"]
            elif A is None:
                d = diag[(j["prompt_index"], j["question_index"])]
                own += d["think_text"] == j["think_text"] and d["seed"] == j["seed"] and d["max_tokens"] == j["max_tokens"] and d["messages"][1:] == j["messages"]
        want = len(jobs) if (A == B or A is None) else 0; ok = mine == len(jobs) and own == want; bad += not ok
        what = "the source rollout's own context" if A == B else ("the diagonal pair with the system message" if A is None else "no diagonal check")
        print(f"{name}: {len(jobs)} jobs ({len(meta['skipped'])} skipped); context = template + stored block: {mine}/{len(jobs)}; same as {what}: {own}/{want}", flush=True)
    print("CHECK", "PASS" if bad == 0 else f"FAIL ({bad})")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument("--build", action="store_true"); ap.add_argument("--self_check", action="store_true"); ap.add_argument("--generate", action="store_true")
    ap.add_argument("--source", choices=["prefill_only", "system", "system_prefill"], required=True)
    ap.add_argument("--cells", default="", help="pair mode: comma list of A__B"); ap.add_argument("--roles", default="", help="role mode: comma list of roles")
    ap.add_argument("--no_system_prompt", action="store_true", help="role mode: each role's own thinking with no system prompt")
    ap.add_argument("--by_prompt_index", default="", help="cell prefix X: write --out_dir/X<k>/responses/<persona>.jsonl (arm A: A, arm B: B)")
    ap.add_argument("--question_count", type=int, default=N_Q)
    ap.add_argument("--run2x2", default=""); ap.add_argument("--jobs_dir", required=True); ap.add_argument("--out_dir", default="")
    ap.add_argument("--roles_dir", default=str(REPO / "data/roles/instructions"))
    ap.add_argument("--tensor_parallel_size", type=int, default=1); ap.add_argument("--gpu_memory_utilization", type=float, default=0.95)
    a = ap.parse_args()
    if bool(a.cells) == bool(a.roles) or bool(a.roles) != a.no_system_prompt:
        ap.error("give --cells, or --no_system_prompt with --roles")
    U = units(a)
    if a.build or a.self_check:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")
    if a.build:
        jd = Path(a.jobs_dir); jd.mkdir(parents=True, exist_ok=True)
        for name, A, B in U:
            out = jd / f"{name}.jsonl"
            if out.exists(): print(f"skip {name} (exists)"); continue
            meta, jobs = build(name, A, B, a.source, a.run2x2, a.roles_dir, tok, a.question_count)
            tmp = out.with_suffix(".jsonl.tmp")
            with open(tmp, "w") as f:
                f.write(json.dumps(meta) + "\n")
                for j in jobs: f.write(json.dumps(j) + "\n")
            os.replace(tmp, out); print(f"built {name}: {len(jobs)} jobs, {len(meta['skipped'])} skipped", flush=True)
    if a.self_check:
        sys.exit(self_check(a, tok))
    if a.generate:
        from vllm import SamplingParams
        from assistant_axis.generation import VLLMGenerator
        from assistant_axis.protocol import QWEN3_THINKING_SAMPLER as S
        out_dir = Path(a.out_dir)
        def dest(name, P, k): return out_dir / f"{a.by_prompt_index}{k}" / "responses" / f"{P}.jsonl" if a.by_prompt_index else out_dir / f"{name}.jsonl"
        todo = []
        for name, A, B in U:
            P = A or B   # the persona a --by_prompt_index file is named after
            if all(dest(name, P, k).exists() for k in range(5)): print(f"skip {name} (exists)"); continue
            lines = [json.loads(l) for l in open(Path(a.jobs_dir) / f"{name}.jsonl")]; todo.append((name, P, lines[0], lines[1:]))
        if not todo: print("nothing to do"); return
        g = VLLMGenerator(model_name="Qwen/Qwen3-32B", max_model_len=4352, tensor_parallel_size=a.tensor_parallel_size, gpu_memory_utilization=a.gpu_memory_utilization,
                          temperature=S["temperature"], max_tokens=MAX_TOKENS, top_p=S["top_p"], top_k=S["top_k"], enable_thinking=True, seed=BASE_SEED)
        g.load(); tok = g.llm.get_tokenizer(); t0 = time.time()
        flat = [(name, j) for name, _, _, jobs in todo for j in jobs]
        params = [SamplingParams(temperature=S["temperature"], top_p=S["top_p"], top_k=S["top_k"], max_tokens=j["max_tokens"], seed=j["seed"], skip_special_tokens=False) for _, j in flat]
        outs = g.llm.generate([j["prompt"] for _, j in flat], params)
        for (name, j), o in zip(flat, outs):
            if list(o.prompt_token_ids) != tok(j["prompt"], add_special_tokens=False).input_ids: sys.exit(f"prompt ids differ for {name} p{j['prompt_index']} q{j['question_index']}")
        import jsonlines
        cond = f"swap_{a.source}" + ("_noprompt" if a.no_system_prompt else ""); n = 0
        for name, P, meta, jobs in todo:
            groups = {}
            for j in jobs:
                c = outs[n].outputs[0]; n += 1
                groups.setdefault(dest(name, P, j["prompt_index"]), []).append(dict(
                    system_prompt=j["system_prompt"], prompt_index=j["prompt_index"], question_index=j["question_index"], question=j["question"],
                    thinking_prefill=j["thinking_prefill"], conditioning=cond, finish_reason=str(c.finish_reason) if c.finish_reason is not None else None,
                    stop_reason=c.stop_reason, n_generated_tokens=len(c.token_ids), label="pos", system_role=meta["system_role"], prefill_role=meta["prefill_role"],
                    think_source=meta["think_source"], source_line=j["source_line"], seed=j["seed"], max_tokens=j["max_tokens"],
                    conversation=j["messages"] + [{"role": "assistant", "content": j["think_text"] + c.text}]))
            for out, rows in groups.items():
                out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(".jsonl.tmp")
                with jsonlines.open(tmp, mode="w") as w:
                    for r in rows: w.write(r)
                os.replace(tmp, out)
        print(f"DONE {len(todo)} units, {len(flat)} answers in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
