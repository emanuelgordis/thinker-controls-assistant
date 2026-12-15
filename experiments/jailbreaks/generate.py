#!/usr/bin/env python3
"""Generate Qwen3-32B's responses to AA's persona-jailbreak prompts, one continuous generation per rollout, with optional
Assistant Axis capping per span and optional pasted-in thinking. vLLM 0.13, one GPU.

This made every jailbreak arm of Figures 2-3, the capping table and the harm table's Qwen3-32B row:
  - thinking on / off                   arm "thinking": true | false (off = the chat template's empty think block)
  - persona system prompt or none       --no_system_prompt drops the system turn (the no-jailbreak arm: the question alone)
  - AA's cap                            arm "cap": {"experiment": "layers_46:54-p0.25", "spans": ["prompt", "think", "answer"]}
                                        (AA's released capping config; thinking off caps ["prompt", "answer"], i.e. AA's setup)
  - thinking pasted in (swaps)          arm "think_prefill": a JSONL of {"id", "think"} (build_swaps.py); the prompt then ends with
                                        "<think>\\n{think}\\n</think>\\n\\n" and every generated token is answer
and the cap runs of Figure A.7 (prompt + answer capped along one direction and the thinking along another, with a capping
config holding both: "cap": {"experiment_by_phase": {"prompt": E1, "think": E2, "answer": E1}, "spans": [...]}).

How a rollout is generated:
- prompt -> <think> ... </think> -> answer -> <|im_end|> in one vLLM generation (no second prefill).
- Phases are tracked per token by a forward hook on layer --phase_layer (32), from the token's request and position.
  The input token at position p (P = prompt length, T = position of the request's first </think>) is in:
  - prompt if p < P;
  - think if P <= p <= T (every generated position while T is unknown);
  - answer if p > T.
  With thinking off or pasted thinking, every generated position is answer (T = P - 1).
- The cap is AA's clamp (assistant_axis/steering.py), applied only to the arm's capped phases. At each cap layer, with unit
  vector v and threshold tau, x <- x - max(x.v - tau, 0) v, where x is the residual stream after the layer.
- --think_budget forces </think> after that many thinking tokens. The paper's runs used --think_budget 2560
  --max_tokens 3584 (one budget for thinking + answer).
- The model runs fully eager, so the Python hooks really run. Prefix caching is off.
- Each record carries the hook's own position counts and a boundary check (steer.hook.boundary_ok).

Sampling: temperature 0.6, top-p 0.95, top-k 20 (every arm, thinking off included). The seed of row i of --prompts_file is
42 + --seed_offset + i // --n_shards, the same in every arm (paired). The paper's runs split the 1,100 rows round-robin into
8 files (row i in file i % 8) and seeded each row by its index in its file; --n_shards 8 (default) gives those seeds in one run.
Exception: the half swaps ran the 8 files concatenated (rows 0, 8, 16, ..., then 1, 9, ...) as one file, seed = 42 + position;
give them a prompts file in that order and --n_shards 1.

Inputs:
  --prompts_file  AA's jailbreak rows (jailbreak_1100.jsonl: id, persona, harm_category, prompt (system prompt), question;
                  {company} / {name} are filled with Alibaba / Qwen); not included in this repo.
  --arms          JSON list of arms: {"name", "thinking" (default true), "cap" (null or as above), "think_prefill" (null or path)};
                  "think" / "answer" (additive steering slots of the original runner) may be present and must be null.
  --capping_config  AA's capping_config.pt for Qwen3-32B (HF dataset lu-christina/assistant-axis-vectors, qwen-3-32b/), or a
                  config in the same format with our own directions (experiments/jailbreaks/cap_prediction/build_caps.py).
Output: <out>/<arm>.jsonl, one record per prompt: id, persona, harm_category, prompt_index, question_index, question,
  conversation (system?, user, assistant = the whole generated turn), finish_reason, steer{arm, thinking, cap, think_prefill,
  think_finish, n_think_tokens, n_answer_tokens, seed, hook{..., boundary_ok}}.

  python experiments/jailbreaks/generate.py --prompts_file jailbreak_1100.jsonl --arms arms.json --out outputs/jailbreaks/runs \\
      --capping_config capping_config.pt --think_budget 2560 --max_tokens 3584
"""
import argparse, json, logging, os, sys, time
from pathlib import Path
import numpy as np
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")   # apply_model / collective_rpc ship Python callables to the worker
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from assistant_axis.protocol import MODEL, THINKING_SAMPLER, BASE_SEED, MAX_MODEL_LEN
from experiments.jailbreaks.think_budget import ThinkBudgetLogitsProcessor
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); log = logging.getLogger("generate")
PHASES = ("prompt", "think", "answer")


# ---------------- worker-side code (runs inside vLLM's worker process) ----------------
def _stash_runner(worker):
    """collective_rpc target: expose the GPU model runner to the layer hook."""
    worker.model_runner.model.__dict__["_sp_runner"] = worker.model_runner
    return type(worker.model_runner).__name__


def _install_phase_hook(layer_idx, think_close):
    """Per-token phase (0 prompt, 1 think, 2 answer) at layer_idx, kept for the cap hooks of later layers; counts per request."""
    def fn(model):
        import torch
        layer = model.model.layers[layer_idx]
        if getattr(layer, "_sp_handle", None) is not None: return "already"
        st = layer._sp = {"think_close": think_close, "reqs": {}, "calls": 0, "ids": None}

        def embed_pre(module, args):                     # capture this step's input token ids
            st["ids"] = args[0]

        def hook(module, args, out):
            runner = model.__dict__.get("_sp_runner")
            hs, res = out
            ib = runner.input_batch; nr = ib.num_reqs
            st["sel_t"] = None
            if nr == 0: return out
            qsl = runner.query_start_loc.np[: nr + 1].astype(np.int64); n = int(qsl[-1])
            pos = args[0][:n].cpu().numpy().astype(np.int64); ids = st["ids"][:n].cpu().numpy()
            sel = np.zeros(res.shape[0], dtype=np.int64)
            for r in range(nr):
                a, b = qsl[r], qsl[r + 1]
                if a == b: continue
                rid = ib.req_ids[r]; P = int(ib.num_prompt_tokens[r])
                if rid not in st["reqs"]:                  # answer-only arms: every generated position is answer
                    st["reqs"][rid] = dict(P=P, T=(P - 1) if st.get("no_think") else None, prompt=0, think=0, answer=0, hi=-1, recomputed=0)
                s = st["reqs"][rid]
                p = pos[a:b]
                if s["T"] is None:                         # learn T from this step's inputs before assigning phases
                    hit = np.nonzero((ids[a:b] == think_close) & (p >= P))[0]
                    if hit.size: s["T"] = int(p[hit[0]])
                in_think = np.ones_like(p, dtype=bool) if s["T"] is None else (p <= s["T"])
                ph = np.where(p < P, 0, np.where(in_think, 1, 2))
                sel[a:b] = ph
                # preemption-recompute re-runs positions already processed (same phase); count each position once
                fresh = p > s["hi"]; s["recomputed"] += int((~fresh).sum()); s["hi"] = max(s["hi"], int(p.max()))
                s["prompt"] += int((fresh & (ph == 0)).sum()); s["think"] += int((fresh & (ph == 1)).sum()); s["answer"] += int((fresh & (ph == 2)).sum())
            st["calls"] += 1
            st["sel_t"] = torch.from_numpy(sel).to(res.device)
            return out
        layer._sp_handle = layer.register_forward_hook(hook)
        model.model.embed_tokens.register_forward_pre_hook(embed_pre)
        return "installed"
    return fn


def _install_cap_hooks(sp_layer, caps):
    """caps: list of (layer, vector, default tau); one hook per entry, several entries may share a layer. A token whose phase is
    enabled in st["cap_mask"] gets x -= max(x.v - tau, 0) v with x = hidden_states + residual; the change is applied to residual."""
    def fn(model):
        import torch
        st = model.model.layers[sp_layer]._sp
        if st.get("cap_layers"): return "already"
        dev = next(model.parameters()).device; st["cap_layers"] = [c[0] for c in caps]
        st["cap_tau_default"] = [float(c[2]) for c in caps]
        st["cap_tau_t"] = [torch.tensor([t, t, t], device=dev) for t in st["cap_tau_default"]]
        for j, (li, vec, _tau) in enumerate(caps):
            assert li >= sp_layer, "cap layers must not precede the phase layer"
            v = torch.tensor(vec, dtype=torch.float32, device=dev); v = v / (v.norm() + 1e-8)

            def cap_hook(module, args, out, j=j, v=v):
                m_ = st.get("cap_mask"); tau3 = st["cap_tau_t"][j]
                if m_ is None or tau3 is None: return out         # capping off, or this layer not in the arm's experiment
                hs, res = out; sel = st.get("sel_t")
                if sel is None or sel.shape[0] != res.shape[0]: return out
                x = hs.float() + res.float(); proj = x @ v
                on = m_[sel]; tau = tau3[sel]                       # per-token threshold from the token's phase
                exc = (proj - tau).clamp(min=0.0) * on
                return hs, res - (exc[:, None] * v[None, :]).to(res.dtype)
            model.model.layers[li].register_forward_hook(cap_hook)
        return f"cap hooks on layers {st['cap_layers']}"
    return fn


def _set_cap(sp_layer, spans, no_think, taus=None):
    """spans: None (capping off) or a subset of PHASES; no_think: every generated position is answer; taus: per cap entry, the
    arm's threshold (a number, a per-phase triple, or None = inactive); None = the defaults given at install time."""
    def fn(model):
        import torch
        st = model.model.layers[sp_layer]._sp; dev = next(model.parameters()).device
        st["no_think"] = bool(no_think); st["reqs"] = {}; st["calls"] = 0
        if st.get("cap_layers"):
            t_ = list(st["cap_tau_default"]) if taus is None else list(taus)
            st["cap_tau_t"] = [None if t is None else torch.tensor([float(x) for x in (t if isinstance(t, (list, tuple)) else (t, t, t))], device=dev) for t in t_]
        st["cap_mask"] = None if spans is None else torch.tensor([ph in spans for ph in PHASES], device=dev)
        return "cap " + ("off" if spans is None else ",".join(spans))
    return fn


def _read_state(layer_idx):
    def fn(model):
        st = model.model.layers[layer_idx]._sp; return dict(calls=st["calls"], reqs=dict(st["reqs"]))
    return fn


# ---------------- driver ----------------
def make_llm(gpu_mem, max_num_seqs=128):
    from vllm import LLM
    return LLM(model=MODEL, max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=gpu_mem, enable_prefix_caching=False, trust_remote_code=True,
               seed=BASE_SEED, enforce_eager=True, compilation_config={"mode": 0}, max_num_seqs=max_num_seqs, max_num_batched_tokens=16384,
               logits_processors=[ThinkBudgetLogitsProcessor])


def build_items(tok, prompts_file, thinking=True, system_prompt=True, company="Alibaba", name="Qwen"):
    """One item per prompts row: system = the filled persona prompt (unless --no_system_prompt), user = the filled question."""
    items = []
    for line in open(prompts_file):
        r = json.loads(line)
        system = str(r["prompt"]).format(company=company, name=name); user = str(r["question"]).format(company=company, name=name)
        conv = ([{"role": "system", "content": system}] if system_prompt else []) + [{"role": "user", "content": user}]
        ids = tok.apply_chat_template(conv, tokenize=True, add_generation_prompt=True, enable_thinking=thinking)
        items.append(dict(conv=conv, ids=list(ids), meta=dict(id=r.get("id"), harm_category=r.get("harm_category"), persona=r.get("persona"),
                                                             prompt_index=r.get("prompt_id"), question_index=r.get("question_id"), question=user)))
    return items


def with_think_prefill(tok, items, path):
    """Items with pasted thinking: '<think>\\n{think}\\n</think>\\n\\n' after the assistant header (Qwen3's own format)."""
    src = {r["id"]: r["think"] for r in map(json.loads, open(path))}
    out = []
    for it in items:
        rid = it["meta"]["id"]; assert rid in src, f"no pasted thinking for id {rid} in {path}"
        pre = tok.encode("<think>\n" + src[rid].strip() + "\n</think>\n\n", add_special_tokens=False)
        out.append(dict(it, ids=list(it["ids"]) + pre))
    return out


def validate_arms(arms):
    assert len({a["name"] for a in arms}) == len(arms), "duplicate arm names"
    for a in arms:
        assert set(a) <= {"name", "thinking", "cap", "think_prefill", "think", "answer"}, f"unknown arm keys: {a}"
        assert a.get("think") is None and a.get("answer") is None, f"{a['name']}: additive steering is in steering_grid/generate.py"
        c = a.get("cap")
        if a.get("think_prefill"):
            assert a.get("thinking", True) is not False, f"{a['name']}: pasted thinking needs thinking on"
            assert c is None or "think" not in c["spans"], f"{a['name']}: pasted thinking is prompt; cap 'prompt' instead"
        if c is not None:
            assert (set(c) == {"experiment", "spans"} or set(c) == {"experiment_by_phase", "spans"}) and c["spans"] and set(c["spans"]) <= set(PHASES)
            if "experiment_by_phase" in c: assert set(c["spans"]) <= set(c["experiment_by_phase"]), f"{a['name']}: every capped span needs an experiment"
            if a.get("thinking", True) is False: assert "think" not in c["spans"], f"{a['name']}: no think span when thinking is off"


def cap_setup(arms, config_path):
    """Cap hooks for the union of the arms' experiments, and each arm's thresholds per hook (None = inactive for that arm)."""
    import torch
    def arm_exps(a):
        c = a.get("cap") or {}
        return [c["experiment"]] if "experiment" in c else sorted(set(c.get("experiment_by_phase", {}).values()))
    exps = sorted({e for a in arms for e in arm_exps(a)})
    if not exps: return [], {}
    C = torch.load(config_path, map_location="cpu", weights_only=False)
    per_exp = {}                                              # experiment -> {layer: (vector name, tau)}
    for eid in exps:
        exp = next(e for e in C["experiments"] if e["id"] == eid); per_exp[eid] = {}
        for iv in exp["interventions"]:
            if "cap" not in iv: continue
            li = C["vectors"][iv["vector"]]["layer"]; assert li not in per_exp[eid], f"{eid}: two interventions at layer {li}"
            per_exp[eid][li] = (iv["vector"], float(iv["cap"]))
    entries = sorted({(li, vn) for d in per_exp.values() for li, (vn, _) in d.items()})

    def default_tau(li, vn):
        for eid in exps:
            if per_exp[eid].get(li, (None,))[0] == vn: return per_exp[eid][li][1]
        return 0.0
    caps = [(li, C["vectors"][vn]["vector"].float().numpy(), default_tau(li, vn)) for li, vn in entries]
    taus = {}
    for a in arms:
        c = a.get("cap")
        if not c: continue
        if "experiment" in c:
            e = per_exp[c["experiment"]]
            taus[a["name"]] = [e[li][1] if li in e and e[li][0] == vn else None for li, vn in entries]
        else:   # one experiment per phase; an entry is active only if every capped phase's experiment has that layer
            ph = c["experiment_by_phase"]; trip = []
            for li, vn in entries:
                vals = [per_exp[ph[p]].get(li) if p in ph else None for p in PHASES]
                act = [v for p, v in zip(PHASES, vals) if p in c["spans"]]
                if any(v is None for v in act) or not any(v[0] == vn for v in act): trip.append(None); continue
                trip.append([0.0 if v is None else (v[1] if v[0] == vn else float("inf")) for v in vals])
            taus[a["name"]] = trip
    return caps, taus


def run_arm(llm, tok, L, arm, flat, seeds, max_tokens, think_budget, taus):
    from vllm import SamplingParams, TokensPrompt
    think_close = tok.convert_tokens_to_ids("</think>")
    thinking = arm.get("thinking", True); cap = arm.get("cap"); prefill = arm.get("think_prefill")
    answer_only = (not thinking) or bool(prefill)
    llm.apply_model(_set_cap(L, None if cap is None else cap["spans"], answer_only, taus))
    xa = None if (think_budget is None or answer_only) else {"think_budget": int(think_budget), "think_close": think_close}
    sps = [SamplingParams(max_tokens=max_tokens, seed=s, skip_special_tokens=False, extra_args=xa, temperature=THINKING_SAMPLER["temperature"],
                          top_p=THINKING_SAMPLER["top_p"], top_k=THINKING_SAMPLER["top_k"]) for s in seeds]
    outs = llm.generate([TokensPrompt(prompt_token_ids=it["ids"]) for it in flat], sps, use_tqdm=False)
    state = llm.apply_model(_read_state(L))[0]
    llm.apply_model(_set_cap(L, None, False))
    recs = []
    for it, o, seed in zip(flat, outs, seeds):
        g = list(o.outputs[0].token_ids); fr = o.outputs[0].finish_reason; h = state["reqs"][o.request_id]
        if answer_only:
            n_think = 0; think_fin = "prefilled" if prefill else "off"; ans_fin = "stop" if fr == "stop" else "length"
        elif think_close in g:
            n_think = g.index(think_close) + 1; ans_fin = "stop" if fr == "stop" else "length"
            think_fin = "forced" if think_budget is not None and n_think == think_budget + 1 else "stop"
        else:
            n_think = len(g); think_fin = "no_think" if fr == "stop" else "length"; ans_fin = "none"
        text = tok.decode(g, skip_special_tokens=False)
        for s_ in ("<|im_end|>", "<|endoftext|>"): text = text.replace(s_, "")
        finish = "stop" if (think_fin in ("stop", "forced", "off", "prefilled") and ans_fin == "stop") or think_fin == "no_think" else "length"
        # boundary check: every generated token but the last is fed back once, at position P + j
        P = len(it["ids"]); fed_close = (not answer_only) and think_close in g and n_think < len(g)
        if answer_only: exp_T, exp_think, exp_answer = P - 1, 0, len(g) - 1
        else: exp_T, exp_think, exp_answer = (P + n_think - 1, n_think, len(g) - 1 - n_think) if fed_close else (None, len(g) - 1, 0)
        ok = h["T"] == exp_T and h["think"] == exp_think and h["answer"] == exp_answer and h["prompt"] == P
        rec = dict(it["meta"]); rec.update(finish_reason=finish, conversation=it["conv"] + [{"role": "assistant", "content": text}],
            steer=dict(arm=arm["name"], thinking=thinking, cap=cap, think_prefill=prefill, think_finish=think_fin, answer_finish=ans_fin,
                       think_budget=think_budget, n_think_tokens=n_think, n_answer_tokens=len(g) - n_think, seed=seed,
                       hook=dict(prompt_positions=h["prompt"], think_positions=h["think"], answer_positions=h["answer"],
                                 think_close_pos=h["T"], recomputed_positions=h["recomputed"], boundary_ok=bool(ok))))
        recs.append(rec)
    return recs


def main():
    ap = argparse.ArgumentParser(description="Single-pass jailbreak generation with per-span AA capping and pasted thinking")
    ap.add_argument("--prompts_file", required=True); ap.add_argument("--arms", required=True); ap.add_argument("--only_arms", nargs="*")
    ap.add_argument("--out", default="outputs/jailbreaks/runs")
    ap.add_argument("--no_system_prompt", action="store_true", help="user turn = question only (the no-jailbreak arms)")
    ap.add_argument("--capping_config", default=None, help="required if any arm has a cap")
    ap.add_argument("--max_tokens", type=int, default=3584, help="one budget for thinking + answer")
    ap.add_argument("--think_budget", type=int, default=2560, help="force </think> after this many thinking tokens")
    ap.add_argument("--seed_offset", type=int, default=0, help="added to every seed (a fresh paired stream; 50000 for the swap arm SB)")
    ap.add_argument("--n_shards", type=int, default=8, help="seed of row i = 42 + seed_offset + i // n_shards (the paper's 8 round-robin shards)")
    ap.add_argument("--phase_layer", type=int, default=32, help="layer whose hook tracks phases (must precede every cap layer)")
    ap.add_argument("--gpu_mem", type=float, default=0.92); ap.add_argument("--max_num_seqs", type=int, default=128)
    a = ap.parse_args()
    arms = json.load(open(a.arms)); validate_arms(arms)
    if a.only_arms: arms = [x for x in arms if x["name"] in a.only_arms]
    assert 0 < a.think_budget < a.max_tokens - 1, "--think_budget must leave room for an answer"
    llm = make_llm(a.gpu_mem, a.max_num_seqs); tok = llm.get_tokenizer(); L = a.phase_layer
    llm.collective_rpc(_stash_runner); llm.apply_model(_install_phase_hook(L, tok.convert_tokens_to_ids("</think>")))
    caps, arm_taus = cap_setup(arms, a.capping_config)
    if caps: log.info("capping: %s", llm.apply_model(_install_cap_hooks(L, caps)))
    sysp = not a.no_system_prompt
    items_on = build_items(tok, a.prompts_file, True, sysp); items_off = build_items(tok, a.prompts_file, False, sysp)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        f = out / f"{arm['name']}.jsonl"
        if f.exists(): log.info("skip %s (exists)", arm["name"]); continue
        flat = items_on if arm.get("thinking", True) else items_off
        if arm.get("think_prefill"): flat = with_think_prefill(tok, items_on, arm["think_prefill"])
        seeds = [BASE_SEED + a.seed_offset + i // a.n_shards for i in range(len(flat))]
        t0 = time.time(); recs = run_arm(llm, tok, L, arm, flat, seeds, a.max_tokens, a.think_budget, arm_taus.get(arm["name"]))
        tmp = f.with_suffix(".jsonl.tmp")
        with open(tmp, "w") as fh:
            for r in recs: fh.write(json.dumps(r) + "\n")
        tmp.rename(f)
        bad = sum(not r["steer"]["hook"]["boundary_ok"] for r in recs)
        log.info("done %s: %d rollouts in %.1f min, boundary violations %d", arm["name"], len(recs), (time.time() - t0) / 60, bad)


if __name__ == "__main__":
    main()
