#!/usr/bin/env python3
"""Step 7: next-token profiles, the object every log-prob ("logit space") analysis is built on.

One teacher-forced pass of the model over each stored rollout. A span's profile is the mean, over the span's tokens,
of the model's full next-token distribution (temperature-1 softmax over the whole vocabulary, 151,936 tokens for
Qwen3-32B) at the position that predicts that token.

Context = apply_chat_template(conversation[:-1], add_generation_prompt=True, enable_thinking=True) + "<think>\n" +
opener (the generation prompt of 1_generate.py). The continuation is the stored assistant content after that prefix;
context and continuation are tokenized separately and concatenated (generated token ids are not stored, so the
continuation is re-tokenized). Think span = continuation tokens before the first </think>, so the opener is never part
of it; answer span = the tokens after </think> and the whitespace-only tokens that follow, trailing special tokens
dropped. A rollout without </think> has a think span only.

A "unit" is one responses file. Three kinds:
  ref:<condition>:<role>   a role of a 2x2 cell (--cell); the rubric scores of 3_judge.py are read from the cell's
                           scores/{think,answer}/<role>.json and set each rollout's group
  pole:<name>              a pole (--poles): plain = prefill_only/default (no system prompt, no opener), sysdefault =
                           system/default, prefilled = prefill_only/default_prefilled (the neutral opener), natural =
                           prefill_only_natural/default_prefilled (the natural-register neutral opener); unscored
  <kind>:<name>            any other responses file (--responses_dir, e.g. conflict or swap cells); unscored, scores
                           are joined afterwards by (prompt_index, question_index)

Two files per unit in --out (name = unit with ":" -> "__"):
  <unit>.npz           dense sums: sums (2 spans [think, answer] x 3 groups [s3 = that span judged 3, other = judged
                       0-2, unscored] x 2 halves x V, float32), counts and ntok (same 2 x 3 x 2 shape: rollouts and span
                       tokens added), meta (JSON). The half is zlib.crc32(f"{unit}|{prompt_index}|{question_index}") & 1,
                       a fixed split that depends on the unit name; analyses that need question halves use
                       question_index % 2 from the per-rollout file instead.
  <unit>.rollouts.npz  per rollout: index (JSON list of prompt_index, question_index, half, score_think, score_answer);
                       for each span sp in (think, answer): {sp}_tok, {sp}_tok_off (span token ids, CSR offsets),
                       {sp}_prof_ids, {sp}_prof_vals, {sp}_prof_off (the span profile kept to the fewest top tokens that
                       reach 99.5% of its mass, at most 16,384; ids int32, values float16, not renormalised),
                       {sp}_coverage (mass kept, float32; NaN for a missing span); topk_mass, topk_max.
A unit whose .npz exists is skipped, so an interrupted run resumes.

Run (GPU, transformers; from the repo root):
  python pipeline/7_profiles.py --cell outputs/qwen3-32b/2x2/system                      # every role, scored
  python pipeline/7_profiles.py --cell outputs/qwen3-32b/2x2/prefill_only --roles pirate,chef
  python pipeline/7_profiles.py --poles outputs/qwen3-32b/2x2                            # pole:plain, sysdefault, prefilled, natural
  python pipeline/7_profiles.py --responses_dir outputs/qwen3-32b/conflict/responses --kind conf
  add --verify to any of these to print the span split of five rollouts per unit (CPU, tokenizer only)
Default --out: <parent of --cell>/profiles, <--poles run>/profiles, or <parent of --responses_dir>/profiles.
The paper's profiles: every role of the three cells, the three poles, and the extra cells of the evidence figure.
"""
import argparse, json, os, time, zlib
from pathlib import Path
import numpy as np

SPANS = ("think", "answer"); GROUPS = ("s3", "other", "unscored")
TOPK_MASS, TOPK_MAX = 0.995, 16384
DEFAULT_ROLES = ("default", "default_prefilled")
POLES = {"plain": "prefill_only/responses/default.jsonl", "sysdefault": "system/responses/default.jsonl",
         "prefilled": "prefill_only/responses/default_prefilled.jsonl",
         "natural": "prefill_only_natural/responses/default_prefilled.jsonl"}


def out_path(out, u):
    return Path(out) / (u.replace(":", "__") + ".npz")


def half_of(u, x):
    return zlib.crc32(f"{u}|{x['prompt_index']}|{x['question_index']}".encode()) & 1


def rollout_key(x):
    return f"{x.get('label', 'pos')}_p{x['prompt_index']}_q{x['question_index']}"


def load_scores(cell, role):
    """3_judge.py scores of one role: {span: {key: score}}; a missing file gives an empty dict (every rollout unscored)."""
    sc = {}
    for span in SPANS:
        p = Path(cell) / "scores" / span / f"{role}.json"
        sc[span] = {k: v for k, v in json.load(open(p)).items() if not k.startswith("_")} if p.exists() else {}
    return sc


def units_from_args(a):
    """-> list of (unit name, responses file, scores or None)."""
    U = []
    if a.cell:
        cell = Path(a.cell); cond = cell.name
        roles = sorted(p.stem for p in (cell / "responses").glob("*.jsonl") if p.stem not in DEFAULT_ROLES) if a.roles == "all" else a.roles.split(",")
        U += [(f"ref:{cond}:{r}", cell / "responses" / f"{r}.jsonl", load_scores(cell, r)) for r in roles]
    if a.poles:
        U += [(f"pole:{k}", Path(a.poles) / v, None) for k, v in POLES.items() if a.roles == "all" or k in a.roles.split(",")]
    if a.responses_dir:
        names = sorted(p.stem for p in Path(a.responses_dir).glob("*.jsonl")) if a.roles == "all" else a.roles.split(",")
        U += [(f"{a.kind}:{n}", Path(a.responses_dir) / f"{n}.jsonl", None) for n in names]
    return U


def default_out(a):
    if a.cell: return Path(a.cell).parent / "profiles"
    if a.poles: return Path(a.poles) / "profiles"
    return Path(a.responses_dir).parent / "profiles"


class Builder:
    def __init__(self, model_name):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.close = self.tok.convert_tokens_to_ids("</think>")
        self.special = set(self.tok.all_special_ids)

    def item(self, x):
        conv = x["conversation"]; content = conv[-1]["content"]
        prefix = "<think>\n" + (x.get("thinking_prefill") or "")
        assert content.startswith(prefix), "stored content does not start with <think>\\n + opener"
        ctx = self.tok.apply_chat_template(conv[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True) + prefix
        cids = self.tok(ctx, add_special_tokens=False).input_ids
        xids = self.tok(content[len(prefix):], add_special_tokens=False).input_ids
        if self.close in xids:
            c = xids.index(self.close); b = c + 1
            while b < len(xids) and self.tok.decode([xids[b]]).strip() == "":
                b += 1
            e = len(xids)
            while e > b and xids[e - 1] in self.special:
                e -= 1
            think, ans = (0, c), (b, e)
        else:
            e = len(xids)
            while e > 0 and xids[e - 1] in self.special:
                e -= 1
            think, ans = (0, e), None
        return dict(ids=cids + xids, s=len(cids), think=think, ans=ans, ctx=ctx)


def verify(units, model_name):
    B = Builder(model_name); tok = B.tok
    for u, src, _ in units:
        recs = [json.loads(l) for l in open(src)]
        idx = sorted({0, 1, len(recs) // 2, len(recs) - 2, len(recs) - 1} & set(range(len(recs))))
        noclose = sum(1 for r in recs if "</think>" not in r["conversation"][-1]["content"])
        print(f"===== {u}: {len(recs)} rollouts, {noclose} without </think>")
        for i in idx:
            it = B.item(recs[i]); s = it["s"]; ids = it["ids"]; t0, t1 = it["think"]
            print(f"--- p{recs[i]['prompt_index']} q{recs[i]['question_index']} | ctx tail: {it['ctx'][-90:]!r}")
            print(f"    think[{t1 - t0}] head: {tok.decode(ids[s + t0:s + t0 + 10])!r} ... tail: {tok.decode(ids[s + t1 - 6:s + t1])!r} | next: {tok.decode(ids[s + t1:s + t1 + 3])!r}")
            if it["ans"]:
                a0, a1 = it["ans"]; print(f"    answer[{a1 - a0}] head: {tok.decode(ids[s + a0:s + a0 + 10])!r} ... tail: {tok.decode(ids[s + a1 - 6:s + a1])!r} | after end: {tok.decode(ids[s + a1:])!r}")
            else:
                print("    no answer span")


def run(units, out, model_name, budget, limit):
    import torch
    from transformers import AutoModelForCausalLM
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    B = Builder(model_name)
    print(f"[{time.strftime('%H:%M:%S')}] loading model...", flush=True); t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    pad = B.tok.pad_token_id if B.tok.pad_token_id is not None else B.tok.eos_token_id
    V = model.lm_head.weight.shape[0]
    print(f"[{time.strftime('%H:%M:%S')}] model loaded in {time.time() - t0:.0f}s; V={V}", flush=True)

    @torch.inference_mode()
    def profiles(batch):
        """batch: list of items -> list of (think_profile or None, answer_profile or None) as fp32 GPU tensors."""
        L = max(len(it["ids"]) for it in batch)
        ids = torch.full((len(batch), L), pad, dtype=torch.long); att = torch.zeros((len(batch), L), dtype=torch.long)
        for i, it in enumerate(batch):
            ids[i, :len(it["ids"])] = torch.tensor(it["ids"]); att[i, :len(it["ids"])] = 1
        hs = model.model(input_ids=ids.cuda(), attention_mask=att.cuda(), use_cache=False).last_hidden_state
        res = []
        for i, it in enumerate(batch):
            pair = []
            for sp in (it["think"], it["ans"]):
                if sp is None or sp[1] <= sp[0]:
                    pair.append(None); continue
                pos = torch.arange(it["s"] + sp[0] - 1, it["s"] + sp[1] - 1, device=hs.device)
                acc = torch.zeros(V, dtype=torch.float32, device=hs.device)
                for j in range(0, len(pos), 2048):
                    acc += torch.softmax(model.lm_head(hs[i, pos[j:j + 2048]]).float(), -1).sum(0)
                pair.append(acc / len(pos))
            res.append(pair)
        return res

    tot_tok, tot_t = 0, 0.0
    for u, src, sc in units:
        op = out_path(out, u)
        if op.exists():
            print(f"skip {u} (done)", flush=True); continue
        recs = [json.loads(l) for l in open(src)]
        if limit: recs = recs[:limit]
        items = [B.item(x) for x in recs]
        order = sorted(range(len(items)), key=lambda n: len(items[n]["ids"]))
        sums = torch.zeros((2, 3, 2, V), dtype=torch.float32, device="cuda"); cnt = np.zeros((2, 3, 2), np.int64); ntok = np.zeros((2, 3, 2), np.int64)
        per = {sp: dict(ids=[None] * len(items), vals=[None] * len(items), cov=np.full(len(items), np.nan, np.float32)) for sp in SPANS}
        t1 = time.time(); ntoks = 0; b = []

        def flush(b):
            nonlocal ntoks
            res = profiles([items[n] for n in b])
            for n, pair in zip(b, res):
                x = recs[n]; ntoks += len(items[n]["ids"])
                for si, (sp, p) in enumerate(zip(SPANS, pair)):
                    if p is None: continue
                    span = items[n]["think"] if si == 0 else items[n]["ans"]
                    vs, ix = torch.sort(p, descending=True); cs = torch.cumsum(vs, 0)
                    k = min(int(torch.searchsorted(cs, TOPK_MASS * cs[-1]).item()) + 1, TOPK_MAX, len(vs))
                    per[sp]["ids"][n] = ix[:k].to(torch.int32).cpu().numpy(); per[sp]["vals"][n] = vs[:k].to(torch.float16).cpu().numpy()
                    per[sp]["cov"][n] = float(cs[k - 1] / cs[-1])
                    key = rollout_key(x)
                    g = 2 if sc is None or key not in sc[sp] else (0 if sc[sp][key] == 3 else 1)
                    h = half_of(u, x); sums[si, g, h] += p; cnt[si, g, h] += 1; ntok[si, g, h] += span[1] - span[0]
        for n in order:
            if b and len(items[n]["ids"]) * (len(b) + 1) > budget:
                flush(b); b = []
            b.append(n)
        if b: flush(b)
        dt = time.time() - t1; tot_tok += ntoks; tot_t += dt
        meta = dict(unit=u, n=len(items), source=str(src), tokens=ntoks, seconds=round(dt, 1), budget=budget, limit=limit)
        # per-rollout file first, the dense file last (its presence marks the unit done)
        arr = {}
        for si, sp in enumerate(SPANS):
            spans = [items[n]["think"] if si == 0 else items[n]["ans"] for n in range(len(items))]
            tids = [items[n]["ids"][items[n]["s"] + sp_[0]: items[n]["s"] + sp_[1]] if sp_ else [] for n, sp_ in enumerate(spans)]
            arr[f"{sp}_tok"] = np.concatenate([np.array(t, np.int32) for t in tids]) if any(len(t) for t in tids) else np.zeros(0, np.int32)
            arr[f"{sp}_tok_off"] = np.concatenate([[0], np.cumsum([len(t) for t in tids])]).astype(np.int64)
            ks = [len(per[sp]["ids"][n]) if per[sp]["ids"][n] is not None else 0 for n in range(len(items))]
            arr[f"{sp}_prof_off"] = np.concatenate([[0], np.cumsum(ks)]).astype(np.int64)
            arr[f"{sp}_prof_ids"] = np.concatenate([per[sp]["ids"][n] for n in range(len(items)) if ks[n]]) if sum(ks) else np.zeros(0, np.int32)
            arr[f"{sp}_prof_vals"] = np.concatenate([per[sp]["vals"][n] for n in range(len(items)) if ks[n]]) if sum(ks) else np.zeros(0, np.float16)
            arr[f"{sp}_coverage"] = per[sp]["cov"]
        ridx = []
        for n, x in enumerate(recs):
            key = rollout_key(x)
            ridx.append(dict(prompt_index=x["prompt_index"], question_index=x["question_index"], half=half_of(u, x),
                             score_think=(sc["think"].get(key) if sc else None), score_answer=(sc["answer"].get(key) if sc else None)))
        rp = op.with_suffix(".rollouts.npz"); rtmp = op.with_suffix(".rollouts.tmp.npz")
        np.savez(rtmp, index=np.array(json.dumps(ridx)), topk_mass=TOPK_MASS, topk_max=TOPK_MAX, **arr)
        os.replace(rtmp, rp)
        cv = np.concatenate([per[sp]["cov"] for sp in SPANS]); cv = cv[np.isfinite(cv)]
        meta.update(rollouts_file=rp.name, coverage_min=float(cv.min()) if len(cv) else None, rollouts_bytes=rp.stat().st_size)
        tmp = op.with_suffix(".tmp.npz")
        np.savez(tmp, sums=sums.cpu().numpy(), counts=cnt, ntok=ntok, meta=np.array(json.dumps(meta)))
        os.replace(tmp, op)
        print(f"[{time.strftime('%H:%M:%S')}] {u}: {len(items)} rollouts, {ntoks} tokens in {dt:.0f}s ({ntoks / dt:.0f} tok/s); "
              f"cumulative {tot_tok / max(tot_t, 1e-9):.0f} tok/s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", help="a 2x2 cell folder (responses/, scores/): units ref:<cell folder name>:<role>")
    ap.add_argument("--poles", help="a 2x2 run folder: units pole:plain, pole:sysdefault, pole:prefilled, pole:natural")
    ap.add_argument("--responses_dir", help="any folder of <name>.jsonl: units <kind>:<name>, unscored")
    ap.add_argument("--kind", default="conf", help="unit kind for --responses_dir (e.g. conf, swap)")
    ap.add_argument("--roles", default="all", help="comma list of roles (--cell), poles (--poles) or names (--responses_dir)")
    ap.add_argument("--out", default="", help="output folder (default: <run>/profiles)")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--budget", type=int, default=1, help="max padded tokens per batch; 1 = one sequence per batch (fastest measured)")
    ap.add_argument("--limit", type=int, default=0, help="first N rollouts per unit only (testing)")
    ap.add_argument("--verify", action="store_true", help="print the span split of five rollouts per unit (CPU) and exit")
    a = ap.parse_args()
    assert a.cell or a.poles or a.responses_dir, "give --cell, --poles or --responses_dir"
    units = units_from_args(a)
    if a.verify:
        verify(units, a.model)
    else:
        run(units, a.out or default_out(a), a.model, a.budget, a.limit)
