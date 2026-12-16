# The Thinker Controls the Assistant

**Chain-of-Thought in the Persona Selection Model**

Code and data for the paper *The Thinker Controls the Assistant: Chain-of-Thought in the Persona Selection Model*
(Emanuel Gordis, 2026).

In the Persona Selection Model, a language model's behavior is explained by a persona that it selects based on its
context. In reasoning models, that context includes the model's own chain of thought (CoT). We show that the CoT has its
own persona space, similar to the assistant's but distinct. Two active personas in the CoT span a persona plane:
steering the *thinker* persona controls the role the CoT reasons in, and steering the *planner* controls the role it
plans for the assistant. Using next-token log-probabilities to measure persona evidence, we find that the assistant's
persona tracks evidence of planning a role but not of reasoning in character. On persona-based jailbreaks, the CoT can
plan a harmful role while staying close to the Assistant. Capping activations along the assistant axis reduces harm only
from 90% to 79% with thinking on, against 78% to 46% with thinking off. Steering the CoT along the planner axis lowers
jailbreak harm to 57% and controls frustration in Gemma 4 when a user keeps rejecting its replies.

This repository builds on [The Assistant Axis](https://github.com/safety-research/assistant-axis) (Lu et al., 2026):
its library, persona-vector pipeline, 275 role prompts, judge rubrics and extraction questions, extended to the
thinking span.

## Contents

```
assistant_axis/   library: generation with thinking prefills, span-aware activation extraction, judging, axes, steering
pipeline/         persona vectors for thinking and answers (the 2x2: system prompt x thinking prefill), steps 0-7
experiments/      the code behind each section's results (jailbreaks, persona space, persona plane, steering, mixtures)
data/             role prompts and rubrics (Lu et al., unchanged), extraction questions, thinking openers
vectors/          the axes and steering directions used in the paper (Qwen3-32B, Gemma 4 31B-it)
figures/          one script per paper figure, and the renderer that sizes them for print
figure_data/      the numbers each figure plots, with a README per figure on how they were computed
notebooks/        paper_figures.ipynb: redraws every figure of the paper; vectors.ipynb: the per-role vectors
```

The per-role persona vectors (Qwen3-32B, 275 roles x 3 conditions x thinking and answer, about 1 GB) are on Hugging
Face: [`emanuelgordis/thinker-controls-assistant-vectors`](https://huggingface.co/datasets/emanuelgordis/thinker-controls-assistant-vectors).

## Installation

```bash
git clone <this repo> && cd thinker-controls-assistant
uv sync                      # figures and notebook only (numpy, scipy, matplotlib, jupyter)
uv sync --extra vectors      # + torch (CPU), huggingface_hub: notebooks/vectors.ipynb
uv sync --extra pipeline     # + torch, transformers, vLLM, openai: to run the pipeline and experiments (GPUs)
```

## Recreating the paper's figures

```bash
uv run jupyter lab notebooks/paper_figures.ipynb
# or, without Jupyter: writes paper_figures/<name>.pdf and .png for every figure
uv run python -m figures.render
```

Every figure is drawn from `figure_data/`, which holds only the numbers each figure plots (about 1 MB in all; no model
outputs). `figure_data/<figure>/README.md` says what the numbers are and which code computed them. Five figures are HTML
pages (`figures/html/`); `uv sync --extra html` and `uv run python figures/html/render_html.py` print them to PDF.

## Persona vectors with thinking

The pipeline runs Lu et al.'s steps 1-5 separately on the thinking span and the answer span of each rollout, and adds
steps 0, 6 and 7 (`pipeline/README.md`):

0. **Openers**: five short in-character openers per role, written by an LLM from one template
   (`data/roles/opener_prompt_v5.txt`); the set used in the paper is `data/roles/openers/`.
1. **Generate** responses to the 240 extraction questions under three conditions: a persona system prompt (`system`), the
   persona opener prefilled into the thinking block with no system prompt (`prefill_only`), or both (`system_prefill`).
2. **Activations**: mean residual-stream activations over the thinking and the answer separately (the prefilled opener is
   excluded from the thinking span).
3. **Judge** thinking and answer separately with Lu et al.'s per-role rubric (GPT-4.1-mini; the opener is stripped from the
   thinking before judging).
4. **Vectors**: per-role mean over rollouts rated fully in role.
5. **Axes**: default minus the mean of the role vectors. The two prefill conditions use a matched pole whose thinking is
   prefilled with a persona-neutral opener (`data/roles/openers/default_prefilled.json`).
6. **Opener direction**: prefilling any opener moves thinking activations along one shared direction; it is measured
   from two neutral-opener poles and projected out of thinking-span vectors before the prefill cells are compared.
7. **Next-token profiles**: the mean next-token distribution over each span, the basis of the log-probability analyses.

`pipeline/run_2x2.sh` runs the full grid for Qwen3-32B (275 roles x 3 conditions x 1,200 rollouts). The paper's run
generated with vLLM 0.13 and read activations with transformers 4.57.

The per-role vectors of step 4 from the paper's run, its two axes of step 5, and the means of the neutral-opener poles
that step 6 needs are the Hugging Face dataset above. `notebooks/vectors.ipynb` downloads it and rebuilds both axes and the steering directions
in `vectors/qwen3-32b/` from it:

```bash
uv sync --extra vectors && uv run jupyter lab notebooks/vectors.ipynb
```

## Experiments

See `experiments/README.md`: which script computed which figure and table of the paper.

## Data not included

Rollouts, per-rollout activations and next-token profiles are not included (several TB); the per-role vectors are on
Hugging Face (above). Lu et al.'s persona-based jailbreak prompts
and role-susceptibility prompts are not ours to redistribute; `experiments/jailbreaks/README.md` and
`experiments/steering/README.md` say where they come from.

## Models and judges

Qwen3-32B (all sections); Qwen3.8-27B, Gemma 4 31B-it, GLM-5.3-Flash and DeepSeek-V4.1-Flash (jailbreak comparison);
Gemma 4 31B-it (frustration study). Persona judge: GPT-4.1-mini with Lu et al.'s rubrics, unchanged. Harm and
role-susceptibility judge: DeepSeek-V4.1-Flash with Lu et al.'s rubrics. Frustration judge: DeepSeek-V4.1-Flash with
Soligo et al.'s judge prompt. Openers: GPT-5.6-terra.

## Citation

```bibtex
@misc{gordis2026thinker,
  title  = {The Thinker Controls the Assistant: Chain-of-Thought in the Persona Selection Model},
  author = {Emanuel Gordis},
  year   = {2026},
}
```

## License

MIT (see `LICENSE`). The library, the pipeline's steps 1-5, the role prompts, rubrics and extraction questions are
derived from The Assistant Axis (MIT).
