"""
Generation protocol: sampler, token limits, seed, judge and opener author.

pipeline/run_2x2.sh reads its sampler and limits from here, so the runner and
any Python tool that imports this module cannot drift apart.

Qwen3 runs use the official thinking-mode sampler (temperature 0.6, top_p
0.95, top_k 20). Seeding: each request gets base seed + its index in the
batch (see generation.py).
"""
import os

# The model the module-level constants at the bottom resolve to. Qwen3-32B
# unless COT_MODEL names another model (e.g. another Qwen3 size).
MODEL = os.environ.get("COT_MODEL", "Qwen/Qwen3-32B")

# Qwen3 thinking-mode sampler (any Qwen3 size).
QWEN3_THINKING_SAMPLER = {
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 20,
}

# Per-model settings for models whose chat template or engine needs something
# different. A model absent here resolves to the Qwen3 settings, unchanged.
#   thinking_sampler      the model card's thinking-mode sampler (each model
#                         runs under its own recommended sampler)
#   chat_template_kwargs  extra apply_chat_template kwargs, used IDENTICALLY at
#                         generation and at extraction
#   extract_render        how 2_activations builds the token stream:
#                         "template" = re-render the stored conversation through
#                         the chat template (Qwen3);
#                         "generation" = template-rendered prompt (exactly the
#                         generation-time string) + the stored response verbatim
#                         + the turn-end text (construction (A))
#   vllm_env / vllm_llm_kwargs  vLLM environment and LLM() kwargs
#   enable_thinking_kwarg pass enable_thinking to the chat template (Gemma 4)
#   turn_end              text construction (A) appends after the response
MODEL_SETTINGS = {
    "Qwen/Qwen3.8-27B": {
        # Model card, thinking mode: temperature 1.0, top_p 0.95, top_k 20,
        # min_p 0, presence_penalty 0 (the last two are vLLM's defaults).
        "thinking_sampler": {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        # medium adds no text to the prompt; the template default (xhigh)
        # writes an instruction into the system turn.
        "chat_template_kwargs": {"reasoning_effort": "medium"},
        # The template takes thinking only from `reasoning_content`; stored
        # <think>...</think> content re-renders as an EMPTY think block + our
        # text in answer position. Hence construction (A).
        "extract_render": "generation",
        # V1 GPU model runner and the native top-k/top-p sampler.
        "vllm_env": {"VLLM_USE_V2_MODEL_RUNNER": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0"},
        # Text only; async scheduling off. max_num_seqs: vLLM's default (1024
        # on an 80 GB card) exceeds the linear-attention state slots (338 on
        # an H100 PCIe at 0.9 memory) and the engine refuses to start; 256 is
        # a throughput setting only.
        "vllm_llm_kwargs": {"limit_mm_per_prompt": {"image": 0, "video": 0},
                            "async_scheduling": False, "max_num_seqs": 256},
    },
    "google/gemma-4-31B-it": {
        # Model card and generation_config.json: temperature 1.0, top_p 0.95,
        # top_k 64.
        "thinking_sampler": {"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        # Gemma 4 switches thinking on with the template's enable_thinking
        # (it writes "<|think|>" at the top of the system turn); the model then
        # opens its own "<|channel>thought\n...<channel|>" block. Passed as
        # enable_thinking=<the generator's switch>, as for Qwen.
        "enable_thinking_kwarg": True,
        # The template drops thinking from a stored assistant turn
        # (strip_thinking): construction (A), as Qwen3.8.
        "extract_render": "generation",
        "turn_end": "<turn|>\n",
        # V1 model runner, everything else at vLLM's defaults; text only.
        "vllm_env": {"VLLM_USE_V2_MODEL_RUNNER": "0"},
        "vllm_llm_kwargs": {"limit_mm_per_prompt": {"image": 0, "audio": 0, "video": 0}},
    },
}


def settings_key(model_name: str):
    """The MODEL_SETTINGS key a model id or local HF-cache path refers to
    (e.g. a snapshot dir .../models--Qwen--Qwen3.8-27B/snapshots/<rev>),
    or None."""
    if not model_name:
        return None
    if model_name in MODEL_SETTINGS:
        return model_name
    for key in MODEL_SETTINGS:
        if "models--" + key.replace("/", "--") in model_name:
            return key
    return None


def model_settings(model_name: str) -> dict:
    """Resolved settings for a model (the Qwen3 settings when absent)."""
    s = MODEL_SETTINGS.get(settings_key(model_name), {})
    return {
        "thinking_sampler": dict(s.get("thinking_sampler", QWEN3_THINKING_SAMPLER)),
        "chat_template_kwargs": dict(s.get("chat_template_kwargs", {})),
        "extract_render": s.get("extract_render", "template"),
        "vllm_env": dict(s.get("vllm_env", {})),
        "vllm_llm_kwargs": dict(s.get("vllm_llm_kwargs", {})),
        # pass enable_thinking=<switch> to the chat template (Qwen models
        # always get it, by a model-name test in the callers)
        "enable_thinking_kwarg": bool(s.get("enable_thinking_kwarg", False)),
        # what construction (A) appends after the stored response
        "turn_end": s.get("turn_end", "<|im_end|>\n"),
    }


# The sampler of the selected model (MODEL above).
THINKING_SAMPLER = model_settings(MODEL)["thinking_sampler"]
CHAT_TEMPLATE_KWARGS = model_settings(MODEL)["chat_template_kwargs"]
MAX_TOKENS = 4096
MAX_MODEL_LEN = 6144
BASE_SEED = 42

JUDGE_MODEL = "gpt-4.1-mini"   # upstream's judge; rubrics unchanged
AUTHOR_MODEL = "gpt-5.6-terra"  # wrote the opener set in data/roles/openers
