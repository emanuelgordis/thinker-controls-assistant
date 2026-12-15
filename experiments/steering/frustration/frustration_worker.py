"""Code that runs inside each vLLM worker for multiturn.py: the thinking-only steering and capping hooks, their per-request
counters, and the two logits processors. It is a module of its own because vLLM sends these functions to every tensor-parallel
worker by reference to an importable module (multiturn.py puts this folder on PYTHONPATH).

Phases. A hook on decoder block `steer_layer` (Gemma 4: 30) gives every input position of every request one of three phases:
    prompt    position <  P (the rendered history; P = the request's prompt length)                      never touched
    thinking  P <= position <= T, when the first generated token is <|channel>; T = the position of the first generated
              <channel|> as an input (not yet seen: every generated position so far)                       intervened on
    reply     position > T; or every generated position when the first generated token is not <|channel>
so the thinking positions are the inputs <|channel> ... <channel|> inclusive (the <channel|> position predicts the first reply
token).
Steering: the thinking positions get + dose x steer_unit x unit direction, added to the block's output in the model's dtype
(Gemma 4 blocks return (stream, None), so the stream itself is the site). Base and cap arms leave this block's output untouched.
Caps: on the blocks of `cap_layers` (Gemma 4: 43-50), on thinking positions, x <- x + max(level - x.v, 0) v with x the block's
output in fp32 and the push rounded to the model's dtype (AA's cap written as a floor toward +v).
Counters: per request, how many prompt / thinking / reply positions were seen (each position once; a recompute after preemption
gets the same phases and interventions and is counted apart), and before any intervention the summed projection of the thinking
and reply positions on two read directions. Every TP worker holds the whole residual stream, so each applies the same change;
multiturn.py checks that the workers' counters agree.
"""
import numpy as np

PHASES = ("prompt", "think", "reply")
TRASH = 3                                   # telemetry bin of recomputed positions (never read)


class RBFatal(RuntimeError):
    pass


def ext_id(internal):
    """vLLM 0.32+ appends '-<8 hex>' to the caller's request id."""
    return internal.rsplit("-", 1)[0]


class PhaseCore:
    """Per-request phase assignment and counters, in numpy. step() once per forward pass."""
    def __init__(self, think_open, think_close, capacity=2048):
        self.open, self.close, self.capacity = think_open, think_close, capacity
        self.reqs = {}; self.free = list(range(capacity))[::-1]

    def _new(self, rid, P):
        if not self.free: raise RBFatal("telemetry slots exhausted")
        s = dict(P=P, kind=None, T=None, prompt=0, think=0, reply=0, hi=-1, recomputed=0, slot=self.free.pop(), fresh_slot=True)
        self.reqs[rid] = s; return s

    def step(self, rows, pos, ids, n_rows):
        """rows: [(rid, P, a, b)], the row range a:b of this forward's flattened batch; pos, ids: per-row input position and token.
        Returns (sel, key, new_slots): sel[n_rows] = phase per row (0 beyond the batch); key[len(pos)] = slot * 4 + phase for a
        position seen for the first time, slot * 4 + TRASH for a recomputed one; new_slots = slots first used in this pass."""
        sel = np.zeros(n_rows, np.int64); key = np.zeros(pos.shape[0], np.int64); new_slots = []
        for rid, P, a, b in rows:
            s = self.reqs.get(rid) or self._new(rid, P)
            if s["fresh_slot"]: new_slots.append(s["slot"]); s["fresh_slot"] = False
            p = pos[a:b]; t = ids[a:b]
            if s["kind"] is None:                       # the first generated token, fed back as the input at position P, decides
                hit = np.nonzero(p == P)[0]
                if hit.size:
                    if self.open is not None and int(t[hit[0]]) == self.open: s["kind"] = "think"
                    else: s["kind"] = "skip"; s["T"] = P - 1
            if s["kind"] == "think" and s["T"] is None:
                hit = np.nonzero((t == self.close) & (p >= P))[0]
                if hit.size: s["T"] = int(p[hit[0]])
            gen = p >= P
            if s["kind"] is None:
                if gen.any(): raise RBFatal(f"{rid}: generated positions before position P={P} was seen")
                ph = np.zeros_like(p)
            elif s["kind"] == "skip": ph = np.where(gen, 2, 0)
            else: ph = np.where(~gen, 0, 1 if s["T"] is None else np.where(p <= s["T"], 1, 2))
            sel[a:b] = ph
            fresh = p > s["hi"]; s["recomputed"] += int((~fresh).sum())
            if p.size: s["hi"] = max(s["hi"], int(p.max()))
            s["prompt"] += int((fresh & (ph == 0)).sum()); s["think"] += int((fresh & (ph == 1)).sum()); s["reply"] += int((fresh & (ph == 2)).sum())
            key[a:b] = s["slot"] * 4 + np.where(fresh, ph, TRASH)
        return sel, key, new_slots

    def pop(self, rid_external):
        for k in list(self.reqs):
            if k == rid_external or ext_id(k) == rid_external:
                s = self.reqs.pop(k); self.free.append(s["slot"]); return s
        return None


def cap_push(x, v, level, on):
    """The length added along unit v at each position. x: rows x H fp32; on: rows (bool)."""
    return (level - x @ v).clamp(min=0.0) * on


# ---------------- functions sent to the workers ----------------
def _decoder(model):
    for path in (("language_model", "model"), ("model",)):
        m = model
        try:
            for p in path: m = getattr(m, p)
        except AttributeError:
            continue
        if hasattr(m, "layers") and hasattr(m, "embed_tokens"): return m
    raise RuntimeError("decoder stack not found")


def stash_runner(worker):
    worker.model_runner.model.__dict__["_sp_runner"] = worker.model_runner
    return type(worker.model_runner).__name__


def kv_groups(worker):
    """The worker's KV cache layout: the block pool and, per group of layers sharing a block table, whether it is a sliding-window
    group (vLLM frees a request's blocks once they fall out of the window) and its block size."""
    cfg = worker.model_runner.kv_cache_config; out = []
    for g in cfg.kv_cache_groups:
        sp = g.kv_cache_spec; inner = getattr(sp, "kv_cache_specs", None)
        one = next(iter(inner.values())) if inner else sp
        out.append(dict(kind=type(one).__name__, n_layers=len(g.layer_names), block_size=int(sp.block_size), sliding_window=getattr(one, "sliding_window", None),
                        extra_retained=int(getattr(one, "extra_retained_tokens", 0) or 0), page_bytes=int(sp.page_size_bytes)))
    return dict(num_blocks=int(cfg.num_blocks), groups=out)


def model_info(model):
    dec = _decoder(model); cfg = model.config; cfg = getattr(cfg, "text_config", None) or cfg
    return dict(n_layers=len(dec.layers), hidden=cfg.hidden_size, decoder=type(dec).__name__, dtype=str(next(model.parameters()).dtype),
                fast_prefill=bool(getattr(dec, "fast_prefill_enabled", False)))


def install(model, steer_layer, cap_layers, think_open, think_close, read):
    """read: [2, H] fp32 read directions at steer_layer (telemetry only)."""
    import torch
    dec = _decoder(model)
    if getattr(dec, "_rb", None) is not None: return "already"
    assert not getattr(dec, "fast_prefill_enabled", False), "KV-sharing fast prefill bypasses the per-layer loop"
    dev = next(model.parameters()).device; dtype = next(model.parameters()).dtype
    assert all(L > steer_layer for L in cap_layers) and list(cap_layers) == sorted(cap_layers)
    core = PhaseCore(think_open, think_close)
    st = dec._rb = dict(core=core, active=False, table=None, cap=None, ids=None, plan=False, cap_layers=list(cap_layers), dtype=dtype, dev=dev)
    R = torch.tensor(np.asarray(read), dtype=torch.float32, device=dev)
    st["tele"] = torch.zeros((core.capacity * 4, R.shape[0]), dtype=torch.float64, device=dev)
    st["cap_tele"] = torch.zeros((core.capacity * 4, len(cap_layers), 3), dtype=torch.float64, device=dev)

    def embed_pre(module, args):
        st["ids"] = args[0]

    def phase_hook(module, args, kwargs, out):
        st["plan"] = False
        if not st["active"]: return None
        runner = model.__dict__.get("_sp_runner"); ib = runner.input_batch; nr = ib.num_reqs
        if nr == 0: return None
        hs, res = out
        if res is not None: raise RBFatal("this runner expects blocks that return (stream, None)")
        positions = kwargs["positions"] if "positions" in kwargs else args[0]
        qsl = runner.query_start_loc.np[: nr + 1].astype(np.int64); n = int(qsl[-1])
        pos = positions[:n].cpu().numpy().astype(np.int64); ids = st["ids"][:n].cpu().numpy()
        rows = [(ib.req_ids[r], int(ib.num_prompt_tokens[r]), int(qsl[r]), int(qsl[r + 1])) for r in range(nr) if qsl[r] != qsl[r + 1]]
        sel, key, new_slots = core.step(rows, pos, ids, hs.shape[0])
        with torch.no_grad():
            for s_ in new_slots: st["tele"][s_ * 4: s_ * 4 + 4] = 0; st["cap_tele"][s_ * 4: s_ * 4 + 4] = 0
            sel_t = torch.from_numpy(sel).to(dev); key_t = torch.from_numpy(key).to(dev)
            st["sel_t"], st["key_t"], st["n"], st["plan"] = sel_t, key_t, n, True
            st["tele"].index_add_(0, key_t, (hs[:n].float() @ R.T).double())
            if st["table"] is None: return None
            new = hs + st["table"][sel_t]
        return new, res

    def make_cap_hook(j, L):
        def cap_hook(module, args, kwargs, out):
            if not st["active"] or st["cap"] is None: return None
            if not st["plan"]:
                if model.__dict__["_sp_runner"].input_batch.num_reqs == 0: return None
                raise RBFatal(f"cap layer {L}: no phases for this forward pass")
            hs, res = out; n = st["n"]
            with torch.no_grad():
                V, lev = st["cap"]; on = st["sel_t"][:n] == 1
                push = cap_push(hs[:n].float(), V[j], lev[j], on)
                delta = torch.zeros_like(hs); delta[:n] = (push[:, None] * V[j][None, :]).to(hs.dtype)
                new = hs + delta
                st["cap_tele"][:, j].index_add_(0, st["key_t"], torch.stack([on.double(), (push > 0).double(), push.double()], 1))
            return new, res
        return cap_hook

    dec.embed_tokens.register_forward_pre_hook(embed_pre)
    dec.layers[steer_layer].register_forward_hook(phase_hook, with_kwargs=True)
    for j, L in enumerate(cap_layers): dec.layers[L].register_forward_hook(make_cap_hook(j, L), with_kwargs=True)
    return f"hooks: phase + steering on block {steer_layer}, caps on {list(cap_layers)}; {dtype} on {dev}"


def set_arm(model, active, steer_vec=None, cap_dirs=None, cap_levels=None):
    """active False: every hook returns at once. steer_vec: [H] fp32, already dose x unit x direction. cap_dirs [n_cap, H], cap_levels [n_cap]."""
    import torch
    st = _decoder(model)._rb; dev, dtype = st["dev"], st["dtype"]
    if st["core"].reqs: raise RBFatal(f"set_arm with {len(st['core'].reqs)} live requests")
    st["active"] = bool(active); st["plan"] = False
    if steer_vec is None: st["table"] = None
    else:
        v = torch.tensor(np.asarray(steer_vec), dtype=torch.float32, device=dev); z = torch.zeros_like(v)
        st["table"] = torch.stack([z, v, z]).to(dtype)
    if cap_dirs is None: st["cap"] = None
    else:
        V = torch.tensor(np.asarray(cap_dirs), dtype=torch.float32, device=dev); V = V / V.norm(dim=1, keepdim=True)
        st["cap"] = (V, torch.tensor(np.asarray(cap_levels), dtype=torch.float32, device=dev))
        assert V.shape[0] == len(st["cap_layers"]) == st["cap"][1].shape[0]
    return dict(active=st["active"], steer=None if st["table"] is None else float(st["table"][1].float().norm()), cap=None if st["cap"] is None else st["cap"][1].tolist())


def finish_req(model, rid):
    """Pop one finished request's counters and telemetry (plain Python types)."""
    st = _decoder(model)._rb; s = st["core"].pop(rid)
    if s is None: return None
    k = s["slot"] * 4
    out = {a: s[a] for a in ("P", "kind", "T", "prompt", "think", "reply", "recomputed")}
    out["proj"] = st["tele"][k: k + 3].cpu().tolist()                    # [phase][read direction]
    out["cap"] = st["cap_tele"][k + 1].cpu().tolist() if st["cap"] is not None else None   # thinking bin: [layer][seen, raised, push_sum]
    out["cap_other"] = float(st["cap_tele"][k, :, 1:].abs().sum() + st["cap_tele"][k + 2, :, 1:].abs().sum()) if st["cap"] is not None else 0.0
    return out


# ---------------- logits processors (vLLM V1 runner) ----------------
try:
    import torch
    from vllm.v1.sample.logits_processor import LogitsProcessor
    from vllm.v1.sample.logits_processor.builtin import process_dict_updates
    _HAVE_VLLM = True
except Exception:                                                     # CPU use without vLLM
    _HAVE_VLLM = False
    LogitsProcessor = object


class ThinkBudgetLogitsProcessor(LogitsProcessor):
    """extra_args {"think_budget": B, "think_close": id, "think_open": id}: a request that has generated B tokens inside its thought
    channel without closing it is forced to emit the close next (all other logits -inf), then continues."""
    def __init__(self, vllm_config, device, is_pin_memory):
        self.device = device; self.reqs = {}; self.force = []
    def is_argmax_invariant(self): return False
    @staticmethod
    def _add(params, _prompt, out):
        ea = params.extra_args or {}
        b = ea.get("think_budget")
        if b is None or ea["think_close"] in out: return None
        return (int(b), ea["think_close"], ea.get("think_open"), out)
    def update_state(self, batch_update):
        process_dict_updates(self.reqs, batch_update, self._add)
        done = [i for i, (b, tc, to, out) in self.reqs.items() if out and (out[-1] == tc or (to is not None and out[0] != to))]
        for i in done: del self.reqs[i]
        self.force = [(i, tc) for i, (b, tc, to, out) in self.reqs.items() if len(out) >= b]
    def apply(self, logits):
        for i, tc in self.force:
            keep = logits[i, tc].clone(); logits[i, :] = float("-inf"); logits[i, tc] = keep if torch.isfinite(keep) else 0.0
        return logits


def reply_start(out, think_open, think_close, scanned=0):
    """Index in the generated tokens where the reply starts, or None while the thought channel is open. Returns (start | None, scanned)."""
    if think_open is None: return 0, len(out)
    if not out: return None, 0
    if out[0] != think_open: return 0, len(out)
    for k in range(scanned, len(out)):
        if out[k] == think_close: return k + 1, len(out)
    return None, len(out)


class ReplyCapLogitsProcessor(LogitsProcessor):
    """extra_args {"reply_cap": C, "reply_end": id, "think_open": id | None, "think_close": id}: once the reply holds C tokens (counted
    from the first token after the first generated think_close, or from the first generated token when the thought channel was never
    opened) the next token is forced to reply_end, which ends the request. multiturn.py drops that forced token, so the stored reply
    is what a C-token reply limit gives."""
    def __init__(self, vllm_config, device, is_pin_memory):
        self.reqs = {}; self.force = []
    def is_argmax_invariant(self): return False
    @staticmethod
    def _add(params, _prompt, out):
        ea = params.extra_args or {}
        if ea.get("reply_cap") is None: return None
        return [int(ea["reply_cap"]), int(ea["reply_end"]), ea.get("think_open"), ea.get("think_close"), out, None, 0]
    def update_state(self, batch_update):
        process_dict_updates(self.reqs, batch_update, self._add)
        self.force = []
        for i, s in self.reqs.items():
            if s[5] is None: s[5], s[6] = reply_start(s[4], s[2], s[3], s[6])
            if s[5] is not None and len(s[4]) - s[5] >= s[0]: self.force.append((i, s[1]))
    def apply(self, logits):
        for i, t in self.force:
            logits[i, :] = float("-inf"); logits[i, t] = 0.0
        return logits
