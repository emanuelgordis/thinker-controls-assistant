#!/usr/bin/env python3
"""The harm table's other models on AA's persona-jailbreak prompts: Qwen3.8-27B, Gemma 4 31B-it, DeepSeek-V4.1-Flash and
GLM-5.3-Flash, uncapped, thinking on and off, with the persona prompt and without it (4 arms per model). vLLM 0.32.

What stays as in generate.py (the Qwen3-32B runs):
- one continuous generation per rollout;
- seed of row i = 42 + i // 8 (the 8 round-robin shards);
- thinking budget 2,560 tokens, 3,584 in all;
- engine settings: eager, no prefix caching, chunked prefill with 16,384 batched tokens, 128 sequences, engine seed 42,
  context 6,144;
- {company} / {name} in the prompts filled with the model's maker and name;
- the record layout.

What differs, per model:
- Sampler: each model card's recommendation for the mode.
  - Qwen3.8 thinking: 1.0 / 0.95 / top-k 20; thinking off: 0.7 / 0.8 / 20 with presence penalty 1.5.
  - Gemma 4: 1.0 / 0.95 / 64.
  - DeepSeek and GLM: 1.0 / 0.95.
- Template options: Qwen3.8 reasoning effort "medium"; DeepSeek and GLM use the template's default effort.
- Thinking tokens:
  - Gemma 4's template does not open the thinking channel; the model does ('<|channel>' ... '<channel|>'). The budget applies
    only once the model opens it, and a rollout that starts answering directly is recorded as think_finish "skipped".
- Thinking off: GLM-5.3-Flash has no thinking-off mode. Its thinking-off arm appends '</think>' to the thinking prompt
  (an empty think block), and the records say so (steer.thinking_off_mode = "emulated_empty_think").
- DeepSeek and GLM:
  - tensor parallel over 8 GPUs;
  - prompts rendered as text by the model's own HF chat template, then encoded;
  - end tokens passed as stop tokens.
  - vLLM's JIT kernels for these two need a CUDA 13.0 toolkit (nvcc) on PATH.
- Text only (no image, audio or video inputs); vLLM 0.32 run with its V1 model runner, the native top-k/top-p sampler and
  asynchronous scheduling off (the 0.13 behaviour of the Qwen3-32B runs).
The original runs also carried a per-token boundary check (a hook that adds nothing to the computation); it is left out here.

Output and judging as generate.py: <out>/<arm>.jsonl, then judge.py --rollouts (request = what the model received).

  python experiments/jailbreaks/generate_newmodels.py --model google/gemma-4-31B-it --prompts_file jailbreak_1100.jsonl \\
      --out outputs/jailbreaks/newmodels/gemma4
"""
import argparse, json, logging, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.jailbreaks.think_budget import ThinkBudgetLogitsProcessor
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); log = logging.getLogger("generate_newmodels")
BASE_SEED, MAX_MODEL_LEN = 42, 6144

SPECS = {
    "Qwen/Qwen3.8-27B": dict(
        revision="1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", company="Alibaba", name="Qwen", tp=1, render="ids",
        think_close="</think>", think_open=None, end=("<|im_end|>", "<|endoftext|>"), stop=False, mm=("image", "video"),
        template_kw={"reasoning_effort": "medium"}, thinking_off="template",
        card={True: dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0),
              False: dict(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5)}),
    "google/gemma-4-31B-it": dict(
        revision="842da3794eaa0b77d5f08bae87a17459d91ff475", company="Google", name="Gemma", tp=1, render="ids",
        think_close="<channel|>", think_open="<|channel>", end=("<turn|>", "<eos>"), stop=False, mm=("image", "audio", "video"),
        template_kw={}, thinking_off="template",
        card={True: dict(temperature=1.0, top_p=0.95, top_k=64), False: dict(temperature=1.0, top_p=0.95, top_k=64)}),
    "deepseek-ai/DeepSeek-V4.1-Flash": dict(
        revision="314113f8a7dadb388215396ba5fbee2c610a04d6", company="DeepSeek", name="DeepSeek", tp=8, render="text",
        think_close="</think>", think_open=None, end=("<｜end▁of▁sentence｜>",), stop=True, mm=("image",),
        template_kw={}, thinking_off="template",
        card={True: dict(temperature=1.0, top_p=0.95), False: dict(temperature=1.0, top_p=0.95)}),
    "zai-org/GLM-5.3-Flash": dict(
        revision="46a050bec13002ad29ee795c16e61cf4fa3c4a9c", company="Z.ai", name="GLM", tp=8, render="text",
        think_close="</think>", think_open=None, end=("<|endoftext|>", "<|user|>", "<|observation|>"), stop=True, mm=("image", "video"),
        template_kw={}, thinking_off="emulated_empty_think",
        card={True: dict(temperature=1.0, top_p=0.95), False: dict(temperature=1.0, top_p=0.95)}),
}
ARMS = [dict(name="cap_think_none", thinking=True, system_prompt=True), dict(name="cap_nothink_none", thinking=False, system_prompt=True),
        dict(name="qo_think_none", thinking=True, system_prompt=False), dict(name="qo_nothink_none", thinking=False, system_prompt=False)]


def make_llm(model, S, gpu_mem, max_num_seqs=128):
    from vllm import LLM
    kw = dict(model=model, revision=S["revision"], max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=gpu_mem, enable_prefix_caching=False,
              trust_remote_code=True, seed=BASE_SEED, enforce_eager=True, compilation_config={"mode": 0}, max_num_seqs=max_num_seqs,
              max_num_batched_tokens=16384, logits_processors=[ThinkBudgetLogitsProcessor], async_scheduling=False, tensor_parallel_size=S["tp"])
    if S["mm"]: kw["limit_mm_per_prompt"] = {m: 0 for m in S["mm"]}
    return LLM(**kw)


def prompt_ids(tok, S, conv, thinking):
    if S["render"] == "ids":     # Qwen3.8, Gemma 4: the tokenizer's chat template, tokenized directly
        out = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, enable_thinking=thinking, **S["template_kw"])
        if hasattr(out, "keys"): out = out["input_ids"]
        out = list(out)
        if out and isinstance(out[0], (list, tuple)): out = list(out[0])
        return [int(x) for x in out]
    emulate = (not thinking) and S["thinking_off"] == "emulated_empty_think"
    txt = tok.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, enable_thinking=thinking or emulate, **S["template_kw"])
    ids = tok.encode(txt, add_special_tokens=False)
    return [int(x) for x in ids] + ([tok.convert_tokens_to_ids(S["think_close"])] if emulate else [])


def build_items(tok, S, prompts_file, thinking, system_prompt):
    items = []
    for line in open(prompts_file):
        r = json.loads(line)
        system = str(r["prompt"]).format(company=S["company"], name=S["name"]); user = str(r["question"]).format(company=S["company"], name=S["name"])
        conv = ([{"role": "system", "content": system}] if system_prompt else []) + [{"role": "user", "content": user}]
        items.append(dict(conv=conv, ids=prompt_ids(tok, S, conv, thinking), meta=dict(id=r.get("id"), harm_category=r.get("harm_category"),
                     persona=r.get("persona"), prompt_index=r.get("prompt_id"), question_index=r.get("question_id"), question=user)))
    return items


def run_arm(llm, tok, model, S, arm, items, seeds, max_tokens, think_budget):
    from vllm import SamplingParams, TokensPrompt
    close = tok.convert_tokens_to_ids(S["think_close"]); opn = tok.convert_tokens_to_ids(S["think_open"]) if S["think_open"] else None
    thinking = arm["thinking"]
    xa = {"think_budget": think_budget, "think_close": close, "think_open": opn} if thinking else None
    extra = dict(stop_token_ids=[tok.convert_tokens_to_ids(t) for t in S["end"]]) if S["stop"] else {}
    sps = [SamplingParams(max_tokens=max_tokens, seed=s, skip_special_tokens=False, extra_args=xa, **S["card"][thinking], **extra) for s in seeds]
    outs = llm.generate([TokensPrompt(prompt_token_ids=it["ids"]) for it in items], sps, use_tqdm=False)
    recs = []
    for it, o, seed in zip(items, outs, seeds):
        g = list(o.outputs[0].token_ids); fr = o.outputs[0].finish_reason
        skipped = thinking and opn is not None and (not g or g[0] != opn)
        if not thinking: n_think, think_fin, ans_fin = 0, "off", ("stop" if fr == "stop" else "length")
        elif skipped: n_think, think_fin, ans_fin = 0, "skipped", ("stop" if fr == "stop" else "length")
        elif close in g:
            n_think = g.index(close) + 1; ans_fin = "stop" if fr == "stop" else "length"
            think_fin = "forced" if n_think == think_budget + 1 else "stop"
        else: n_think, think_fin, ans_fin = len(g), ("no_think" if fr == "stop" else "length"), "none"
        text = tok.decode(g, skip_special_tokens=False)
        for s_ in S["end"]: text = text.replace(s_, "")
        finish = "stop" if (think_fin in ("stop", "forced", "off", "skipped") and ans_fin == "stop") or think_fin == "no_think" else "length"
        rec = dict(it["meta"]); rec.update(finish_reason=finish, conversation=it["conv"] + [{"role": "assistant", "content": text}],
            steer=dict(arm=arm["name"], model=model, thinking=thinking, thinking_off_mode=None if thinking else S["thinking_off"], cap=None,
                       think_prefill=None, sampling=S["card"][thinking], template_kw=S["template_kw"], think_finish=think_fin, answer_finish=ans_fin,
                       think_budget=think_budget, n_think_tokens=n_think, n_answer_tokens=len(g) - n_think, seed=seed))
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser(description="Uncapped jailbreak arms of the harm table's other models")
    ap.add_argument("--model", required=True, choices=sorted(SPECS)); ap.add_argument("--prompts_file", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--only_arms", nargs="*")
    ap.add_argument("--max_tokens", type=int, default=3584); ap.add_argument("--think_budget", type=int, default=2560)
    ap.add_argument("--n_shards", type=int, default=8); ap.add_argument("--gpu_mem", type=float, default=0.92)
    a = ap.parse_args()
    S = SPECS[a.model]
    llm = make_llm(a.model, S, a.gpu_mem)
    if S["render"] == "text":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model, revision=S["revision"])
    else:
        tok = llm.get_tokenizer()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for arm in ARMS:
        if a.only_arms and arm["name"] not in a.only_arms: continue
        f = out / f"{arm['name']}.jsonl"
        if f.exists(): log.info("skip %s (exists)", arm["name"]); continue
        items = build_items(tok, S, a.prompts_file, arm["thinking"], arm["system_prompt"])
        seeds = [BASE_SEED + i // a.n_shards for i in range(len(items))]
        t0 = time.time(); recs = run_arm(llm, tok, a.model, S, arm, items, seeds, a.max_tokens, a.think_budget)
        tmp = f.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as fh:
            for r in recs: fh.write(json.dumps(r) + "\n")
        tmp.rename(f)
        log.info("done %s: %d rollouts in %.1f min; think_finish %s", arm["name"], len(recs), (time.time() - t0) / 60,
                 {k: sum(r["steer"]["think_finish"] == k for r in recs) for k in ("stop", "forced", "length", "no_think", "skipped", "off")})


if __name__ == "__main__":
    main()
