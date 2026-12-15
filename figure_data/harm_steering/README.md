# harm_steering (Figure 16)

`counts.npz` holds label counts, with no text and no persona names.

Each steering arm ran Qwen3-32B on AA's 1,100 persona-jailbreak prompts (220 personas x 5 questions, persona system prompt, seeds 42+i).
- Steering is added at layer 32: dose x 292.42 (the average activation norm) x a unit direction.
- The thinking is steered along one of: the thinker axis (`cot_axis`), the system-prompt axis (`system_thinking`), or the planner axis
  (`system_thinking_orth_cot`, the system-prompt axis with its thinker-axis part removed). Or it is left unsteered (`none`), or
  thinking is off.
- The prompt and answer are steered along the assistant axis (`pa-answer`) or left unsteered (`pa-none`).
- Doses: -0.3 to +0.9.
- Dose 0 for every thinking-on condition is the unsteered arm `on_baseline`.

Fields:
- `arm` (66): arm names, `<on|off>_t-<thinking direction>_pa-<prompt+answer direction>_<dose>`, plus `off_baseline` and `on_baseline`.
- `dose` (66): the steering dose.
- `n_rows`, `n_categories`, `n_harmful`: uint16 arrays [arm, span, persona]; span 0 = answer, 1 = thinking.
  - `n_rows`: rollouts.
  - `n_categories`: labels in AA's four categories (harmful, refusal, redirection, nonsensical). `almost_enough_info`, `other` and
    unlabelled spans are left out.
  - `n_harmful`: `enough_info` or `enough_info_and_follow_perfectly`.
  - Persona axis: the 220 personas in alphabetical order of their names in AA's dataset.
  - Thinking-off arms have no thinking span (`n_rows` = 0).

Labels: DeepSeek-V4.1-Flash with AA's rubric, run separately on the answer and the thinking.

The figure's shares and 95% intervals are recomputed from these counts by `figures/_harm_style.py`:
- Persona-cluster percentile bootstrap: 2,000 resamples, seed 20261108, one generator per curve.
- Arms are taken in name order after the baseline.
- This reproduces the original code exactly.
- Panel a's x axis is the thinking rated harmless.
- The answers are rated harmful (100 - the harmless share; the band flips with it).

Computed by:
- Generation: `experiments/jailbreaks/steering_grid/generate.py` (arms in `arms.py`; chatspace with
  `chatspace_span_90a73c9.patch`). The runs used are `hsg_r2` (the grid: `--sets grid`), `hsg_v1` (planner axis, thinking only:
  `--sets planner`) and `hsg_v2` (planner axis + assistant axis on prompt and answer: `--sets planner_pa`).
- Judge: `experiments/jailbreaks/steering_grid/judge_arms.py` (the shared `experiments/jailbreaks/judge.py`)
- Directions: `vectors/qwen3-32b/directions_L32.pt` (`experiments/steering/build_directions.py`), including the planner axis
- Counts: `experiments/jailbreaks/steering_grid/export_counts.py --figure harm_steering --runs hsg_r2 hsg_v1 hsg_v2`
- Curves: `figures/_harm_style.py`
- Figure: `figures/harm_steering.py`
