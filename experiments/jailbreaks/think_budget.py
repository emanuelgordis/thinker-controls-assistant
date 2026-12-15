"""vLLM V1 logits processor that caps the thinking length (used by generate.py and generate_newmodels.py).

A request whose SamplingParams.extra_args hold {"think_budget": B, "think_close": id} is forced to emit the think-close token
as soon as it has generated B tokens without it. All other logits are set to -inf, so a forced close sits at generated index B.
With extra_args["think_open"] = id (Gemma 4, whose thinking channel the model opens itself), the budget applies only to a
request whose first generated token is that id; a request that starts answering directly is never forced.
It lives in an importable module so that vLLM can load it in tensor-parallel worker processes.
"""
import torch
from vllm.v1.sample.logits_processor import LogitsProcessor
from vllm.v1.sample.logits_processor.builtin import process_dict_updates


class ThinkBudgetLogitsProcessor(LogitsProcessor):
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
