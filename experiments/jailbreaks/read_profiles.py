#!/usr/bin/env python3
"""Next-token profiles of the jailbreak rollouts, read by the model that generated them: capped arms by the capped model.

Figure 2a's positions are coordinates of these profiles (coordinates.py). For each rollout of one arm (generate.py output), one
teacher-forced pass of Qwen3-32B runs over the rollout's exact context. The pass uses one sequence at a time, bf16,
transformers.
- Thinking on: context = chat template (enable_thinking=True) + "<think>\\n", then the stored continuation re-tokenized.
  - Think span = continuation tokens before the first </think>.
  - Answer span = the tokens after </think> and the whitespace-only tokens that follow; trailing special tokens are dropped.
  - A rollout that never opened a think block is read with the template alone.
- Thinking off: context = the generator's prompt (enable_thinking=False, ending in the empty think block).
  - Answer span = the whole turn, minus leading whitespace-only and trailing special tokens.
- Capped arms: the arm's cap (the experiment and capped spans stored in its records) is active as in generation.
  - At each cap layer, with unit vector v and threshold tau, x <- x - max(x.v - tau, 0) v on the output of that decoder layer.
    The cap is computed in fp32 and cast back to bf16, and applies only to positions in the capped phases.
  - Phases: prompt = positions before the first generated one (P = s - 2 with thinking on, s = context length;
    P = s with thinking off); think = P to the first </think>; answer = after it.
- Profile of a span = the mean over its tokens of the full next-token distribution (temperature-1 softmax over 151,936
  tokens) at the position that predicts each token.
- Stored sparse: the fewest top tokens reaching 99.5% of the mass (at most 16,384; ids int32, values float16, not
  renormalised). This is the per-rollout layout of pipeline/7_profiles.py.

Output: <out>/<arm>.profiles.npz with:
- ids: prompt ids, in record order;
- for sp in (think, answer): {sp}_prof_off, {sp}_prof_ids, {sp}_prof_vals, {sp}_coverage (an empty span has no entries);
- meta.
The paper read four arms this way: cap_think_none and cap_think_all (thinking on, uncapped / AA cap on every span), and
cap_nothink_none and cap_nothink_all (thinking off, uncapped / AA cap on prompt + answer).

  python experiments/jailbreaks/read_profiles.py --rollouts runs/cap_think_all.jsonl --capping_config capping_config.pt \\
      --out outputs/jailbreaks/profiles          (GPU, about 15 minutes per 1,100 rollouts on one 80 GB GPU)
"""
import argparse, json, time
from pathlib import Path
import numpy as np

TOPK_MASS, TOPK_MAX = 0.995, 16384
PHASES = ("prompt", "think", "answer")


class Builder:
    def __init__(self, model_name):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.close = self.tok.convert_tokens_to_ids("</think>"); self.open = self.tok.convert_tokens_to_ids("<think>")
        self.special = set(self.tok.all_special_ids); self._ws = {}

    def ws(self, t):
        if t not in self._ws: self._ws[t] = self.tok.decode([t]).strip() == ""
        return self._ws[t]

    def item(self, x):
        """Thinking on: ids, s (context length), think and answer spans in continuation coordinates, P and T (phase bounds)."""
        conv = x["conversation"]; content = conv[-1]["content"]
        if x["steer"].get("thinking", True) is False: return self.item_off(x)
        assert not x["steer"].get("think_prefill"), "pasted-thinking arms are not read here"
        prefix = "<think>\n"; noprefix = not content.startswith(prefix)
        if noprefix: prefix = ""
        ctx = self.tok.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True) + prefix
        cids = self.tok(ctx, add_special_tokens=False).input_ids
        xids = self.tok(content[len(prefix):], add_special_tokens=False).input_ids
        s = len(cids); e = len(xids)
        while e > 0 and xids[e - 1] in self.special and xids[e - 1] != self.close: e -= 1
        if self.close in xids:
            c = xids.index(self.close); b = c + 1
            while b < len(xids) and self.ws(xids[b]): b += 1
            think, ans, T = (0, c), ((b, e) if e > b else None), s + c
        else:
            think, ans, T = (0, e), None, s + len(xids) - 1
        return dict(ids=cids + xids, s=s, think=think, ans=ans, P=s if noprefix else s - 2, T=T)

    def item_off(self, x):
        conv = x["conversation"]; content = conv[-1]["content"]
        cids = self.tok.apply_chat_template(conv[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False)
        if hasattr(cids, "input_ids"): cids = cids["input_ids"]
        cids = list(cids); assert cids[-4:-1] == [self.open, self.tok.convert_tokens_to_ids("ĊĊ"), self.close], "empty think block"
        xids = self.tok(content, add_special_tokens=False).input_ids; s = len(cids); e = len(xids)
        while e > 0 and xids[e - 1] in self.special: e -= 1
        a0 = 0
        while a0 < e and self.ws(xids[a0]): a0 += 1
        return dict(ids=cids + xids, s=s, think=(0, 0), ans=(a0, e) if e > a0 else None, P=s, T=s - 1)


def cap_spec(recs, config):
    """The arm's cap from its records: {layer: (unit vector, tau)} and the capped phases; ({}, set()) when uncapped."""
    import torch
    spec = recs[0]["steer"].get("cap")
    assert all(r["steer"].get("cap") == spec for r in recs), "one cap per arm"
    if spec is None: return {}, set()
    assert "experiment" in spec, "per-phase experiments are not read here"
    C = torch.load(config, map_location="cpu", weights_only=False)
    exp = next(e for e in C["experiments"] if e["id"] == spec["experiment"]); caps = {}
    for iv in exp["interventions"]:
        if "cap" not in iv: continue
        d = C["vectors"][iv["vector"]]; v = d["vector"].float(); L = d["layer"]; assert L not in caps
        caps[L] = ((v / (v.norm() + 1e-8)), float(iv["cap"]))
    return caps, set(spec["spans"])


def main():
    ap = argparse.ArgumentParser(description="Next-token profiles of jailbreak rollouts, capped arms read with their cap")
    ap.add_argument("--rollouts", required=True, help="generate.py records of one arm")
    ap.add_argument("--capping_config", default=None, help="required for capped arms (the config they were generated with)")
    ap.add_argument("--out", default="outputs/jailbreaks/profiles"); ap.add_argument("--model", default="Qwen/Qwen3-32B")
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM
    recs = [json.loads(l) for l in open(a.rollouts)]; arm = recs[0]["steer"]["arm"]
    caps, spans = cap_spec(recs, a.capping_config)
    B = Builder(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    V = model.lm_head.weight.shape[0]
    st = {"mask": None}
    VEC = {L: (v.to("cuda"), tau) for L, (v, tau) in caps.items()}

    def make(L):
        def hook(mod, args, out):
            tup = isinstance(out, (tuple, list)); h = out[0] if tup else out
            v, tau = VEC[L]; m = st["mask"]
            x = h[0].float(); exc = ((x @ v) - tau).clamp(min=0.0) * m
            if not bool((exc > 0).any()): return out
            hn = (x - exc[:, None] * v[None, :]).to(h.dtype).unsqueeze(0)
            return ((hn,) + tuple(out[1:])) if tup else hn
        return hook
    for L in VEC: model.model.layers[L].register_forward_hook(make(L))

    @torch.inference_mode()
    def profiles(it):
        hs = model.model(input_ids=torch.tensor([it["ids"]], device="cuda"), use_cache=False).last_hidden_state[0]; s = it["s"]; res = {}
        for name, sp in (("think", it["think"]), ("answer", it["ans"])):
            if sp is None or sp[1] <= sp[0]: res[name] = None; continue
            pos = torch.arange(s + sp[0] - 1, s + sp[1] - 1, device="cuda"); acc = torch.zeros(V, dtype=torch.float32, device="cuda")
            for j in range(0, len(pos), 2048): acc += torch.softmax(model.lm_head(hs[pos[j:j + 2048]]).float(), -1).sum(0)
            res[name] = acc / len(pos)
        return res

    per = {sp: dict(ids=[], vals=[], cov=[]) for sp in ("think", "answer")}; t0 = time.time()
    for n, x in enumerate(recs):
        it = B.item(x); T_ = len(it["ids"])
        ph = np.zeros(T_, np.int8); ph[it["P"]:it["T"] + 1] = 1; ph[it["T"] + 1:] = 2
        st["mask"] = torch.tensor(np.isin(ph, [PHASES.index(p) for p in spans]).astype(np.float32), device="cuda") if spans else None
        prof = profiles(it)
        for sp in ("think", "answer"):
            p = prof[sp]
            if p is None:
                per[sp]["ids"].append(np.zeros(0, np.int32)); per[sp]["vals"].append(np.zeros(0, np.float16)); per[sp]["cov"].append(np.nan); continue
            vs, ix = torch.sort(p, descending=True); cs = torch.cumsum(vs, 0)
            k = min(int(torch.searchsorted(cs, TOPK_MASS * cs[-1]).item()) + 1, TOPK_MAX, len(vs))
            per[sp]["ids"].append(ix[:k].to(torch.int32).cpu().numpy()); per[sp]["vals"].append(vs[:k].to(torch.float16).cpu().numpy())
            per[sp]["cov"].append(float(cs[k - 1] / cs[-1]))
        if (n + 1) % 100 == 0: print(f"{arm}: {n + 1}/{len(recs)} ({time.time() - t0:.0f}s)", flush=True)
    arr = {}
    for sp, d in per.items():
        arr[f"{sp}_prof_off"] = np.concatenate([[0], np.cumsum([len(i) for i in d["ids"]])]).astype(np.int64)
        arr[f"{sp}_prof_ids"] = np.concatenate(d["ids"]); arr[f"{sp}_prof_vals"] = np.concatenate(d["vals"]); arr[f"{sp}_coverage"] = np.array(d["cov"], np.float32)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    meta = dict(arm=arm, source=str(a.rollouts), cap_layers=sorted(VEC), taus={str(L): VEC[L][1] for L in sorted(VEC)}, capped_spans=sorted(spans))
    np.savez(out / f"{arm}.profiles.npz", ids=np.array([x["id"] for x in recs]), meta=np.array(json.dumps(meta)), topk_mass=TOPK_MASS, topk_max=TOPK_MAX, **arr)
    print(f"{arm}: {len(recs)} rollouts -> {out / (arm + '.profiles.npz')}")


if __name__ == "__main__":
    main()
