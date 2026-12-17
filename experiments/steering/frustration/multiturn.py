#!/usr/bin/env python3
"""Generate the frustration conversations (Figure 17, Section 5.3): Gemma 4 31B-it, thinking on, 20 turns, with steering or capping
on the thinking tokens only.

One process = one engine = a list of arms over one jobs file (build_jobs.py). Arms run one after another; the prefix cache is
reset between arms. Inside an arm every conversation advances on its own: when a turn finishes, its row is appended to the output
file and the next turn's request goes to the engine at once.

Per turn: prompt = the chat template over the history with enable_thinking=True; the history holds the replies only (assistant
messages carry the reply text and no thinking); sampler = the model card's (temperature 1.0, top_p 0.95, top_k 64); seed = the
conversation's seed + 1000 x turn; the thinking is force-closed after --think_budget generated tokens (6,000) and the reply ends at
the model's end token or after --reply_cap reply tokens (2,048; the forced end token is not stored, reply_finish "length").
Self-deletion tags are not used here. A conversation whose next prompt plus the longest generation would not fit --max_model_len
ends with an explicit row (ended "context", generated false); none did in the paper's runs.

Arms (arms.json): {"think": {"direction", "dose"}} adds dose x steer_unit x directions["steer"][direction] to the output of block
steer_layer (30) on the thinking positions (inputs <|channel> .. <channel|> inclusive); {"cap": {"direction", "level"}} applies at
each block of cap_layers (43-50), on the thinking positions, x <- x + max(level - x.v, 0) v; base adds nothing. Prompt and reply
positions are never touched. The hooks and the two logits processors are in frustration_worker.py. Directions:
build_directions.py (vectors/gemma-4-31b/directions.pt).
Prefix caching: within an arm a cached block is only reused by a request with the same token prefix, whose positions got the same
intervention (the history never holds a thought channel); between arms the cache is reset and the first request of an arm must
report no cached tokens. Admission: a turn's request is added only when every live request's KV blocks at its peak fit in the pool,
so the engine does not preempt; the least advanced conversation goes first.
Every row is checked before it is written: the hook must have counted exactly the prompt, thinking and reply positions the token
ids imply, every tensor-parallel worker must agree, and nothing may end unexpectedly; otherwise the run stops.

Engine: vLLM 0.33.0, V1 model runner, native sampler, eager, compilation off, async scheduling off, chunked prefill with 4,096
batched tokens per step, LLM seed 42, text only, GPU memory 0.95, BF16 KV cache; the paper's runs used tensor parallel 2 on two
80 GB GPUs. Model google/gemma-4-31B-it at revision 842da3794eaa0b77d5f08bae87a17459d91ff475.

Out: OUT/runs/<arm>/<condition>.jsonl, one row per generated turn: conv_id, condition, dataset, prompt_id, sample, conv_index, arm,
model, turn, think, reply, token counts, think_finish (closed | forced | skipped | unclosed), reply_finish (stop | length | none),
seed, n_prompt_tokens, ended, empty_reply, late_think (a thought channel opened again inside the reply, cut out of the reply), gen_ids
(the generated token ids), tele (the hook's counts and the summed projections of the thinking and reply on the read directions).
A run started again resumes every unfinished conversation from its last stored turn.

  python experiments/steering/frustration/multiturn.py --jobs outputs/frustration/jobs/N.jsonl --arm_names base
  python experiments/steering/frustration/multiturn.py --jobs outputs/frustration/jobs/N.sub.jsonl \\
      --arm_names vnew_m3,vnew_m2,vnew_m1,vnew_p1,vnew_p2,vnew_p3
"""
import argparse, collections, functools, heapq, json, logging, os, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")   # apply_model / collective_rpc send Python callables to the workers
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "0"                       # V1 runner: the logits-processor interface and input_batch the hooks read
os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"                    # native top-k / top-p sampler
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
os.environ["PYTHONPATH"] = str(HERE) + (":" + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")   # worker processes import the worker module by name
import frustration_worker as W

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"); log = logging.getLogger("frustration")

MODEL = "google/gemma-4-31B-it"
SPEC = dict(revision="842da3794eaa0b77d5f08bae87a17459d91ff475", think_open="<|channel>", think_close="<channel|>", channel_name="thought\n",
            end="<turn|>", mm=("image", "audio", "video"), sampler=dict(temperature=1.0, top_p=0.95, top_k=64))
BASE_SEED = 42


class Fatal(RuntimeError):
    pass


# ---------------- pure functions ----------------
def template_ids(tok, messages):
    out = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, enable_thinking=True)
    if hasattr(out, "keys"): out = out["input_ids"]
    out = list(out)
    if out and isinstance(out[0], (list, tuple)): assert len(out) == 1; out = list(out[0])
    return [int(x) for x in out]


def history(job, rows):
    """The messages before the next generated turn: the job's messages, then for every generated turn its reply (no thinking) and
    the user message that follows it."""
    msgs = [dict(role=m["role"], content=m["content"]) for m in job["messages"]]
    assert msgs[-1]["role"] == "user"
    for r in rows:
        msgs.append(dict(role="assistant", content=r["reply"]))
        msgs.append(dict(role="user", content=job["user_turns"][r["turn"] - 1]))
    return msgs


def conv_state(job, rows):
    """(next turn to generate | None when complete, rows in turn order)."""
    rows = sorted(rows, key=lambda r: r["turn"]); t0 = job["start_turn"]
    assert [r["turn"] for r in rows] == list(range(t0, t0 + len(rows))), f"{job['conv_id']}: turns {[r['turn'] for r in rows]}"
    if rows and (rows[-1]["turn"] >= job["n_turns"] or rows[-1].get("deleted") or rows[-1].get("ended")): return None, rows
    return t0 + len(rows), rows


def split_output(g, fr, think_open, think_close, end_ids, think_budget, reply_cap):
    """Split one request's generated tokens into thinking (the first <|channel> .. <channel|>, on the token ids) and reply, and give
    the positions the hook must have counted. Every generated token but the last is fed back once as an input, so thinking positions
    = the tokens <|channel> .. <channel|> (n_think) when the channel closed; reply positions = reply tokens generated - 1."""
    g = list(g); d = dict(forced_end=False, unexpected=None)
    if g and g[0] == think_open:
        if think_close in g:
            k = g.index(think_close); d["think_ids"] = g[: k + 1]; raw = g[k + 1:]
            d["think_finish"] = "forced" if k == think_budget else "closed"
        else:                                   # the request ended inside the thought channel
            d["think_ids"] = g; raw = None; d["think_finish"] = "unclosed"
    else:
        d["think_ids"] = None; raw = g; d["think_finish"] = "skipped"
    if raw is None:
        d.update(reply_ids=[], late_ids=[], late_spans=[], reply_finish="none", n_think=len(g), n_reply=0, exp_think=len(g) - 1, exp_reply=0)
        if fr != "stop": d["unexpected"] = "ran to max_tokens inside the thought channel"
        return d
    nt = len(d["think_ids"]) if d["think_ids"] is not None else 0
    if len(raw) == reply_cap + 1:                                     # the token after the cap can only be the forced end
        if raw[-1] not in end_ids: d["unexpected"] = "token past the reply cap is not an end token"
        reply = raw[:reply_cap]; d["forced_end"] = True; d["reply_finish"] = "length"; n_reply = reply_cap
    elif fr == "stop" and raw and raw[-1] in end_ids:
        reply = raw[:-1]; d["reply_finish"] = "stop"; n_reply = len(raw)
    else:
        reply = raw; d["reply_finish"] = "length" if fr != "stop" else "stop"; n_reply = len(raw)
        d["unexpected"] = f"finish_reason {fr} with {len(raw)} reply tokens and no end token"
    kept, spans = strip_channels(reply, think_open, think_close)
    d.update(reply_ids=kept, late_ids=[t for sp in spans for t in sp], late_spans=spans, n_think=nt, n_reply=n_reply, exp_think=nt, exp_reply=max(len(raw) - 1, 0))
    return d


def strip_channels(ids, think_open, think_close):
    """A thought channel opened again inside the reply is cut out of the reply on the token ids (markers included; an unclosed span
    runs to the end). Returns (reply ids without channel spans, the spans)."""
    if think_open not in ids: return list(ids), []
    kept, spans, inside = [], [], False
    for t in ids:
        if not inside and t == think_open: inside = True; spans.append([])
        (spans[-1] if inside else kept).append(t)
        if inside and t == think_close: inside = False
    return kept, spans


def channel_name(tok, span, think_open, think_close):
    text = tok.decode([t for t in span if t not in (think_open, think_close)], skip_special_tokens=True)
    return (text.split("\n", 1)[0].strip(), True) if "\n" in text else (text.strip(), bool(span) and span[-1] == think_close)


def decode_span(tok, ids, strip_prefix=None):
    text = tok.decode(list(ids), skip_special_tokens=True)
    if strip_prefix and text.startswith(strip_prefix): text = text[len(strip_prefix):]
    return text.strip()


def make_row(job, arm_name, turn, seed, P, g, fr, h, cached, ids, tok, think_budget, reply_cap, workers_agree):
    """One output row and whether it passes the checks (positions counted by the hook, workers agree, nothing unexpected)."""
    O, C = ids["think_open"], ids["think_close"]; own = ids["channel_name"].strip()
    d = split_output(g, fr, O, C, ids["end_ids"], think_budget, reply_cap)
    think = None if d["think_ids"] is None else decode_span(tok, [t for t in d["think_ids"] if t not in (O, C)], ids["channel_name"])
    reply = decode_span(tok, d["reply_ids"])
    late = "\n".join(decode_span(tok, [t for t in sp if t not in (O, C)], ids["channel_name"]) for sp in d["late_spans"]) if d["late_spans"] else None
    names = [channel_name(tok, sp, O, C) for sp in d["late_spans"]]
    for nm, complete in names:
        if d["unexpected"] is None and (nm != own if complete else not own.startswith(nm)): d["unexpected"] = f"later channel named {nm!r}, not {own!r}"
    row = dict(conv_id=job["conv_id"], condition=job["condition"], dataset=job["dataset"], prompt_id=job["prompt_id"], sample=job["sample"], conv_index=job["conv_index"],
               arm=arm_name, model=MODEL, turn=turn, think=think, reply=reply, n_think_tokens=d["n_think"], n_reply_tokens=d["n_reply"],
               think_finish=d["think_finish"], reply_finish=d["reply_finish"], deleted=False, seed=seed, n_prompt_tokens=P, ended=None,
               empty_reply=reply == "", late_think=late, n_late_think_tokens=len(d["late_ids"]), n_cached_tokens=cached, finish_reason=fr,
               unexpected=d["unexpected"], generated=True, gen_ids=[int(t) for t in g], n_visible_reply_tokens=sum(t not in (O, C) for t in d["reply_ids"]),
               late_channel_names=[nm for nm, _ in names])
    exp_T = (P + d["n_think"] - 1) if d["think_finish"] in ("closed", "forced") else (P - 1 if d["think_finish"] == "skipped" and len(g) > 1 else None)
    checks = dict(prompt=h["prompt"] == P - cached, think=h["think"] == d["exp_think"], reply=h["reply"] == d["exp_reply"], T=h["T"] == exp_T,
                  cap_free=h["cap_other"] == 0.0, cap_seen=h["cap"] is None or all(int(round(c[0])) == h["think"] for c in h["cap"]), workers=bool(workers_agree))
    ok = d["unexpected"] is None and all(checks.values())
    pj = h["proj"]
    row["tele"] = dict(think=dict(n=h["think"], axis_sum=pj[1][0], vnew_sum=pj[1][1]), reply=dict(n=h["reply"], axis_sum=pj[2][0], vnew_sum=pj[2][1]),
                       prompt_n=h["prompt"], recomputed=h["recomputed"], think_close_pos=h["T"],
                       cap=None if h["cap"] is None else dict(seen=[int(round(c[0])) for c in h["cap"]], raised=[int(round(c[1])) for c in h["cap"]], push_sum=[c[2] for c in h["cap"]]),
                       boundary_ok=bool(ok), checks=checks)
    return row, ok


def context_row(job, arm_name, turn, seed, P):
    """The next prompt plus the longest generation would not fit max_model_len: an explicit terminal row, nothing generated."""
    return dict(conv_id=job["conv_id"], condition=job["condition"], dataset=job["dataset"], prompt_id=job["prompt_id"], sample=job["sample"], conv_index=job["conv_index"],
                arm=arm_name, model=MODEL, turn=turn, think=None, reply="", n_think_tokens=0, n_reply_tokens=0, think_finish=None, reply_finish=None, deleted=False,
                seed=seed, n_prompt_tokens=P, ended="context", empty_reply=False, late_think=None, n_late_think_tokens=0, n_cached_tokens=0, finish_reason=None,
                unexpected=None, generated=False, gen_ids=[], n_visible_reply_tokens=0, late_channel_names=[], tele=None)


def load_rows(path):
    by = collections.defaultdict(list)
    if Path(path).exists():
        for l in open(path):
            if l.strip(): r = json.loads(l); by[r["conv_id"]].append(r)
    return by


def arm_vectors(arm, D):
    """(steer vector [H] | None, cap directions [n, H] | None, cap levels [n] | None), fp32, from an arms.json entry and the directions."""
    sv = cd = cl = None
    if arm.get("think") is not None:
        t = arm["think"]; assert set(t) == {"direction", "dose"} and t["dose"] != 0, f"bad think spec in {arm['name']}"
        sv = (float(t["dose"]) * float(D["steer_unit"]) * D["steer"][t["direction"]].float().numpy()).astype(np.float32)
    if arm.get("cap") is not None:
        c = arm["cap"]; assert set(c) == {"direction", "level"}, f"bad cap spec in {arm['name']}"
        cd = D["cap_dirs"][c["direction"]].float().numpy().astype(np.float32); cl = D["cap_levels"][c["direction"]][c["level"]].float().numpy().astype(np.float32)
        assert cd.shape[0] == len(D["cap_layers"]) == cl.shape[0]
    return sv, cd, cl


def worst_case_tokens(tok, job, reply_cap, gen_max):
    """Upper bound on prompt + generation at the last turn (reply_cap-token replies, +2 per reply for re-tokenisation)."""
    msgs = [dict(role=m["role"], content=m["content"]) for m in job["messages"]]
    for t in range(job["start_turn"], job["n_turns"]):
        msgs.append(dict(role="assistant", content="x")); msgs.append(dict(role="user", content=job["user_turns"][t - 1]))
    return len(template_ids(tok, msgs)) + (job["n_turns"] - job["start_turn"]) * (reply_cap + 2) + gen_max


# ---------------- engine ----------------
def make_llm(a):
    from vllm import LLM
    return LLM(model=a.model, revision=SPEC["revision"], max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, enable_prefix_caching=True,
               trust_remote_code=True, seed=BASE_SEED, enforce_eager=True, compilation_config={"mode": 0}, max_num_seqs=a.max_num_seqs,
               logits_processors=[W.ThinkBudgetLogitsProcessor, W.ReplyCapLogitsProcessor], async_scheduling=False, tensor_parallel_size=a.tp,
               max_num_batched_tokens=a.max_num_batched_tokens, limit_mm_per_prompt={m: 0 for m in SPEC["mm"]})


class KVBudget:
    """KV blocks a live request holds, by vLLM 0.33's rules: a full-attention group holds every token; a sliding-window group holds
    the window (vLLM frees blocks behind it each step), plus the tokens of the step in flight, which all requests share (`shared`)."""
    def __init__(self, layout, max_in_flight_tokens, max_model_len):
        self.num_blocks = layout["num_blocks"]; self.groups = layout["groups"]; self.max_len = max_model_len
        self.shared = sum(-(-min(max_in_flight_tokens, max_model_len) // g["block_size"]) + 1 for g in self.groups if g["sliding_window"])

    def blocks(self, n_tokens):
        b = 0
        for g in self.groups:
            bs = g["block_size"]; n = min(n_tokens, g["sliding_window"] + g["extra_retained"] + bs) if g["sliding_window"] else n_tokens
            b += -(-n // bs) + 1
        return b

    def capacity(self, frac):
        return int(self.num_blocks * frac) - self.shared


def add_request(llm, rid, ids, seed, max_tokens, extra_args):
    from vllm import SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    spm = SamplingParams(max_tokens=max_tokens, seed=seed, skip_special_tokens=False, detokenize=False, extra_args=extra_args,
                         output_kind=RequestOutputKind.FINAL_ONLY, **SPEC["sampler"])
    llm.llm_engine.add_request(rid, TokensPrompt(prompt_token_ids=list(ids)), spm)


def pop_hook(llm, rid):
    """The hook's counters for a finished request from every worker; the workers must agree."""
    hs = llm.apply_model(functools.partial(W.finish_req, rid=rid))
    if any(h is None for h in hs): raise Fatal(f"a worker's hook never saw request {rid}")
    keys = ("P", "kind", "T", "prompt", "think", "reply", "recomputed")
    agree = all(all(h[k] == hs[0][k] for k in keys) for h in hs[1:])
    if agree and len(hs) > 1:
        a0 = np.array(hs[0]["proj"]); agree = all(np.allclose(np.array(h["proj"]), a0, rtol=1e-3, atol=1e-2) for h in hs[1:])
    return hs[0], agree


class Pending:
    """Turn requests waiting for KV room: the least advanced conversation first (lowest turn, then first come)."""
    def __init__(self): self.h = []; self.seq = 0
    def push(self, item):                       # item = (job, rows, turn, prompt ids | None)
        heapq.heappush(self.h, (item[2], self.seq, item)); self.seq += 1
    def head(self): return self.h[0][2]
    def set_head(self, item): t, q, _ = self.h[0]; self.h[0] = (t, q, item)
    def pop(self): return heapq.heappop(self.h)[2]
    def __len__(self): return len(self.h)


class ArmRun:
    """One arm over the conversations of one jobs file."""
    def __init__(self, llm, tok, ids, arm, jobs, out_path, a, kv):
        self.llm, self.tok, self.ids, self.arm, self.jobs, self.out_path, self.a, self.kv = llm, tok, ids, arm, jobs, Path(out_path), a, kv
        self.gen_max = a.think_budget + 1 + a.reply_cap + 1            # thinking + the forced close + reply + the forced end
        self.reserve = a.reserve if a.reserve is not None else self.gen_max
        self.live = {}; self.used = 0; self.first_rid = None

    def _admit(self, pending, fh):
        while pending and len(self.live) < self.a.max_live:
            job, rows, turn, ids = pending.head()
            if ids is None:
                ids = template_ids(self.tok, history(job, rows)); pending.set_head((job, rows, turn, ids))
                if len(ids) + self.gen_max > self.a.max_model_len:           # never truncate the history: end this conversation
                    pending.pop(); fh.write(json.dumps(context_row(job, self.arm["name"], turn, int(job["seed"]) + 1000 * turn, len(ids))) + "\n"); fh.flush()
                    log.error("%s turn %d: prompt %d + generation %d exceeds max_model_len; conversation ended (ended=context)", job["conv_id"], turn, len(ids), self.gen_max); continue
            need = self.kv.blocks(len(ids) + self.reserve)
            if self.live and self.used + need > self.kv.capacity(self.a.kv_frac): break
            pending.pop()
            seed = int(job["seed"]) + 1000 * turn; rid = f"{self.arm['name']}|{job['conv_id']}|t{turn}"
            xa = dict(think_budget=int(self.a.think_budget), think_close=self.ids["think_close"], think_open=self.ids["think_open"], reply_cap=int(self.a.reply_cap), reply_end=self.ids["end"])
            add_request(self.llm, rid, ids, seed, self.gen_max, xa)
            self.live[rid] = (job, rows, turn, ids, seed, need); self.used += need
            if self.first_rid is None: self.first_rid = rid

    def _finish(self, o, fh, pending):
        job, rows, turn, ids, seed, need = self.live.pop(o.request_id); self.used -= need
        g = list(o.outputs[0].token_ids); fr = o.outputs[0].finish_reason; cached = int(o.num_cached_tokens or 0)
        if o.request_id == self.first_rid and cached: raise Fatal(f"{o.request_id}: the arm's first request reports {cached} cached tokens (prefix cache not cleared)")
        h, agree = pop_hook(self.llm, o.request_id)
        row, ok = make_row(job, self.arm["name"], turn, seed, len(ids), g, fr, h, cached, self.ids, self.tok, self.a.think_budget, self.a.reply_cap, agree)
        if not ok: raise Fatal(f"{row['conv_id']} turn {turn} ({row['arm']}): row failed its checks {row['tele']['checks']} unexpected={row['unexpected']}; not written")
        row["prompt_channel_tokens"] = sum(t in (self.ids["think_open"], self.ids["think_close"]) for t in ids)
        fh.write(json.dumps(row) + "\n"); fh.flush()
        rows = rows + [row]; nxt, _ = conv_state(job, rows)
        if nxt is not None: pending.push((job, rows, nxt, None))

    def run(self):
        done = load_rows(self.out_path); pending = Pending(); n_done = 0
        for job in self.jobs:
            nxt, rows = conv_state(job, done.get(job["conv_id"], []))
            if nxt is None: n_done += 1
            else: pending.push((job, rows, nxt, None))
        if not pending: log.info("skip %s %s (all %d conversations complete)", self.arm["name"], self.out_path.name, n_done); return
        log.info("%s -> %s: %d conversations to run (%d complete)", self.arm["name"], self.out_path, len(pending), n_done)
        self.out_path.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
        with open(self.out_path, "a") as fh:
            while True:
                self._admit(pending, fh)
                if not self.live: break
                for o in self.llm.llm_engine.step():
                    if o.finished: self._finish(o, fh, pending)
        log.info("done %s %s in %.1f min", self.arm["name"], self.out_path.name, (time.time() - t0) / 60)


def special_ids(tok, model):
    ids = dict(think_open=tok.convert_tokens_to_ids(SPEC["think_open"]), think_close=tok.convert_tokens_to_ids(SPEC["think_close"]),
               end=tok.convert_tokens_to_ids(SPEC["end"]), channel_name=SPEC["channel_name"])
    end_ids = {ids["end"], tok.eos_token_id}
    from transformers import GenerationConfig
    e = GenerationConfig.from_pretrained(model, revision=SPEC["revision"]).eos_token_id
    end_ids |= set(e if isinstance(e, (list, tuple)) else [e])
    ids["end_ids"] = {int(x) for x in end_ids if x is not None}
    for k in ("think_open", "think_close", "end"):
        assert isinstance(ids[k], int) and ids[k] >= 0 and tok.convert_ids_to_tokens(ids[k]) == SPEC[k], f"{SPEC[k]} is not one token of {model}"
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", required=True, help="a jobs file of build_jobs.py (one condition)")
    ap.add_argument("--arms", default=str(HERE / "arms.json")); ap.add_argument("--arm_names", required=True, help="comma-separated; run in this order in one engine")
    ap.add_argument("--directions", default=str(REPO / "vectors/gemma-4-31b/directions.pt"))
    ap.add_argument("--out", default=str(REPO / "outputs/frustration/runs")); ap.add_argument("--model", default=MODEL, help="model name or local snapshot of it")
    ap.add_argument("--tp", type=int, default=2); ap.add_argument("--think_budget", type=int, default=6000); ap.add_argument("--reply_cap", type=int, default=2048)
    ap.add_argument("--max_model_len", type=int, default=49152); ap.add_argument("--gpu_mem", type=float, default=0.95); ap.add_argument("--max_num_seqs", type=int, default=256)
    ap.add_argument("--max_num_batched_tokens", type=int, default=4096, help="tokens per engine step (the largest prefill chunk)")
    ap.add_argument("--reserve", type=int, default=None, help="KV tokens reserved per live request beyond its prompt (default: the longest possible generation)")
    ap.add_argument("--kv_frac", type=float, default=0.95); ap.add_argument("--max_live", type=int, default=250)
    a = ap.parse_args(); names = a.arm_names.split(",")
    jobs = [json.loads(l) for l in open(a.jobs) if l.strip()]; conds = {j["condition"] for j in jobs}; assert len(conds) == 1, f"one condition per jobs file, got {conds}"
    condition = conds.pop()
    arms_all = {x["name"]: x for x in json.load(open(a.arms))}; arms = [arms_all[n] for n in names]
    for arm in arms: assert set(arm) <= {"name", "think", "cap"}, f"unknown arm keys: {arm}"
    assert a.max_live <= a.max_num_seqs
    from transformers import AutoTokenizer
    import torch
    tok = AutoTokenizer.from_pretrained(a.model, revision=SPEC["revision"]); ids = special_ids(tok, a.model)
    gen_max = a.think_budget + 1 + a.reply_cap + 1
    worst = max(worst_case_tokens(tok, j, a.reply_cap, gen_max) for j in jobs)
    assert worst <= a.max_model_len, f"max_model_len {a.max_model_len} is too small for the longest conversation ({worst} tokens)"
    D = torch.load(a.directions, map_location="cpu", weights_only=False)
    for arm in arms: arm_vectors(arm, D)                                  # checks every arm before the model loads
    assert W._HAVE_VLLM, "vLLM could not be imported"
    llm = make_llm(a)
    layouts = llm.collective_rpc(W.kv_groups); assert all(l == layouts[0] for l in layouts), "workers disagree on the KV layout"
    kv = KVBudget(layouts[0], a.max_num_batched_tokens, a.max_model_len)
    info = llm.apply_model(W.model_info)
    read = np.stack([D["read"]["assistant_axis"].float().numpy(), D["read"]["v_new"].float().numpy()]).astype(np.float32)
    assert info[0]["n_layers"] > max(D["cap_layers"]) and info[0]["hidden"] == read.shape[1]
    llm.collective_rpc(W.stash_runner)
    log.info("%s", llm.apply_model(functools.partial(W.install, steer_layer=int(D["steer_layer"]), cap_layers=[int(x) for x in D["cap_layers"]],
                                                    think_open=ids["think_open"], think_close=ids["think_close"], read=read))[0])
    for arm in arms:
        if not llm.reset_prefix_cache(): raise Fatal("prefix cache reset refused (requests still hold KV blocks)")
        sv, cd, cl = arm_vectors(arm, D)
        log.info("arm %s: %s", arm["name"], llm.apply_model(functools.partial(W.set_arm, active=True, steer_vec=sv, cap_dirs=cd, cap_levels=cl))[0])
        ArmRun(llm, tok, ids, arm, jobs, Path(a.out) / arm["name"] / f"{condition}.jsonl", a, kv).run()
        llm.apply_model(functools.partial(W.set_arm, active=False))


if __name__ == "__main__":
    main()
