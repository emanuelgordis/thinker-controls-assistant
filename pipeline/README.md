# Pipeline

The Assistant Axis pipeline of [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis),
redone on chain-of-thought: personas are induced either by the system prompt or by
prefilling the thinking block with a short in-character opener, and every rollout is
read twice, once over its thinking (think span) and once over its answer (answer span).

`run_2x2.sh` runs the whole 2x2 as in the paper (Qwen3-32B, thinking on, all 275 roles):

```bash
pipeline/run_2x2.sh outputs/qwen3-32b/2x2 all     # or one of: system system_prefill prefill_only opener
```

## Steps

Run from `pipeline/` (the scripts default to `../data/...`). Every step skips roles it
has already written, so an interrupted step resumes.

| Step | Script | Writes |
|---|---|---|
| 0 | `0_openers.py` | `data/roles/openers/{role}.json`: 5 thinking-block openers per role, one per system prompt, written by gpt-5.6-terra from `data/roles/opener_prompt_v5.txt`. The paper's set is already there; the step is only needed for a new set. |
| 1 | `1_generate.py` | `responses/{role}.jsonl`: 5 system prompts x 240 questions per role (vLLM), with the conditioning below |
| 2 | `2_activations.py` | `activations/{think,answer}/{role}.pt`: per-rollout mean activation at every layer over the think span (opener excluded) and the answer span; `activations/think_bins/{role}.pt`: the same over fixed position bins of the generated thinking. `--fused` keeps only the span means (less memory, same values). |
| 3 | `3_judge.py` | `scores/{think,answer}/{role}.json`: role-adherence score 0-3 for each span, judged separately; the opener is stripped from the think span before judging |
| 4 | `4_vectors.py` | `vectors/{think,answer}/{role}.pt`: per-role mean over score-3 rollouts (at least 50); the default roles average every rollout |
| 5 | `5_axis.py` | `axis_{think,answer}.pt`: pole vector minus the mean of the role vectors, per layer (`--default_roles` names the pole) |
| 6 | `6_opener_direction.py` | `opener_direction.pt`: the opener direction at every layer (below) |
| 7 | `7_profiles.py` | `profiles/`: next-token profiles of every rollout (below); the input of all log-probability analyses |

Rollout keys are `{label}_p{prompt_index}_q{question_index}` in every file.

## The 2x2

| Condition (`--conditioning`) | System prompt | Thinking block | Roles generated | Axis pole |
|---|---|---|---|---|
| `system` | role's | the model's own | 275 + `default` | `default` |
| `system_prefill` | role's | opener + the model's continuation | 275 + `default_prefilled` | `default_prefilled` |
| `prefill_only` | none | opener + the model's continuation | 275 + `default` + `default_prefilled` | `default_prefilled` |

System prompt i is paired with opener i. The fourth cell (no system prompt, no opener)
is the `default` role in `prefill_only`.

Protocol (`assistant_axis/protocol.py`, read by `run_2x2.sh`): Qwen3-32B, thinking on,
temperature 0.6, top_p 0.95, top_k 20, max_tokens 4096, max_model_len 6144, seed 42
(request i is seeded 42 + i), 240 questions x 5 prompts = 1,200 rollouts per role and
condition, judge gpt-4.1-mini. The paper's run generated with vLLM 0.13 and read
activations with transformers 4.57.

## Poles

- `default`: upstream's default role (no system prompt or a generic assistant prompt);
  never prefilled. Pole of the `system` condition, and in `prefill_only` the unprefilled
  control.
- `default_prefilled`: the same five prompts with persona-neutral openers in which the
  model names itself ("I am Qwen, an AI large language model, ...";
  `data/roles/openers/default_prefilled.json`). Matched pole of the two prefill
  conditions, so that the axis does not contain the effect of prefilling as such. These
  openers were written with an earlier version of the opener template, not
  `opener_prompt_v5.txt` (the role openers' template).
- `data/roles/openers_pole_natural/default_prefilled.json`: neutral openers in a
  natural thinking register ("Okay, the first thing I want to get clear about here is").
  A style check, used only to measure the opener direction.

## Removing the opener effect

Prefilling any opener moves the thinking activations along a shared direction, whatever
the opener says. `6_opener_direction.py` measures it per layer as the first right
singular vector of [terra - control, natural - control], the mean `prefill_only`
think-span activations of the two neutral-opener poles minus the unprefilled `default`.

Rule: project the opener direction out of thinking-span vectors (persona vectors, the
pole, rollout means) before interpreting the geometry of the prefill cells, and use the
matched `default_prefilled` pole for those cells. For a think-minus-answer difference,
project the paired difference rather than one bank (`paired_difference` in
`6_opener_direction.py` explains why).

## Next-token profiles (step 7)

`7_profiles.py` runs the model once more over each stored rollout (teacher-forced, transformers) and averages its full
next-token distribution (temperature-1 softmax over the vocabulary) over the think span and over the answer span. One
unit per responses file, two files per unit in `<run>/profiles/`:

- `<unit>.npz`: dense sums per span x score group (judged 3 / judged 0-2 / unscored) x a fixed split into two halves,
  with counts; rated mean profiles come from these.
- `<unit>.rollouts.npz`: each rollout's span token ids and its span profile kept to the top tokens holding 99.5% of the
  mass; per-block coordinates come from these.

```bash
python pipeline/7_profiles.py --cell outputs/qwen3-32b/2x2/system          # ref__system__<role>, scored from scores/
python pipeline/7_profiles.py --poles outputs/qwen3-32b/2x2                # pole__plain, pole__sysdefault, pole__prefilled
python pipeline/7_profiles.py --responses_dir <dir>/responses --kind conf  # any other cell, unscored
```

The analyses built on them are in `experiments/persona_plane/` (README there).

## Unchanged from upstream

The role system prompts and judge rubrics (`eval_prompt` in `data/roles/instructions/`),
the extraction questions (`data/extraction_questions.jsonl`), the role list, the judge
model and call (gpt-4.1-mini) and `4_vectors.py` are upstream's, unchanged.
`data/roles/instructions/default_prefilled.json` is the one addition (its prompts are
those of `default.json`).

## Other models

`assistant_axis/protocol.py` also holds the settings for Qwen3.8-27B and Gemma 4 31B-it:
their model-card thinking samplers, chat-template and vLLM settings, and how
`2_activations.py` builds the token stream (their chat templates do not re-render stored
thinking, so the stream is the generation prompt plus the stored response). Template and
engine settings follow `--model` automatically; the sampler is passed explicitly
(`run_2x2.sh` reads it for `MODEL` from `protocol.py`). The openers were written for
Qwen3-32B.
