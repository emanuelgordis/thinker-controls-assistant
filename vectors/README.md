# Axes and steering directions

PyTorch files (`torch.load(path, map_location='cpu')`).

## Qwen3-32B (`qwen3-32b/`)

| File | Contents |
|---|---|
| `assistant_axis.pt` | (64, 5120) bf16, one row per layer. The answer-space assistant axis, built as in Lu et al.: mean answer activation of the default Assistant (system cell) minus the mean of the 275 role vectors (rollouts rated fully in role), `pipeline/5_axis.py --default_roles default`. |
| `system_prompt_thinking_axis.pt` | (64, 5120) bf16. The same construction on the thinking span of the system cell (thinking that follows a persona system prompt). |
| `directions_L32.pt` | `{'layer': 32, 'norm': 292.4248, 'vectors': {...}}`, unit vectors (5120,) float32 at layer 32. These are the directions the paper steers along. |

The vectors in `directions_L32.pt`:

- `assistant_axis`: the unit assistant axis at layer 32.
- `thinker_axis`: the thinking-space assistant axis. It is the matched neutral-opener thinking pole minus the mean of the 275 prefill-elicited thinking vectors, with the opener direction projected out.
- `system_prompt_axis`: `system_prompt_thinking_axis.pt` at layer 32.
- `planner_axis`: the system-prompt axis with its thinker-axis component removed, then renormalized. It is orthogonal to `thinker_axis`, and its cosine with `system_prompt_axis` is 0.926.
- `opener`: the opener direction. It is the first right singular vector of the two neutral-opener thinking poles (terra and natural register) minus the no-opener thinking default. See `pipeline/6_opener_direction.py`.
- `register`: the reasoning register (appendix). It is the mean over the 275 roles of the prefill-elicited thinking vector minus the system-prompt answer vector, with `opener` and `assistant_axis` projected out jointly.
- `random0`, `random1`: random unit vectors (`numpy.random.default_rng(0)` and `(1)`), the register study's controls.

All of them are built by `experiments/steering/build_directions.py`.

A steering dose `d` adds `d * norm * v` at layer 32, as in Lu et al.; `norm` is the mean residual norm at layer 32.

## Per-role vectors (Hugging Face)

The inputs these files are built from are the dataset
[`emanuelgordis/thinker-controls-assistant-vectors`](https://huggingface.co/datasets/emanuelgordis/thinker-controls-assistant-vectors)
(`qwen3-32b/`, about 1 GB):

- `role_vectors/<condition>_<span>.pt`: the 2x2's per-role vectors (`pipeline/4_vectors.py`), one file per condition
  and span;
- `assistant_axis.pt` and `system_prompt_thinking_axis.pt`: byte-identical to the files here;
- `pole_means.pt`: the per-layer means of the neutral-opener poles and their no-opener control, which the opener
  direction is built from.

Its README describes every file. `notebooks/vectors.ipynb` rebuilds the two axes and `directions_L32.pt` from it.

## Gemma 4 31B-it (`gemma-4-31b/`)

`directions.pt` holds the steering and capping directions for the frustration study (Section 5.3), built from Gemma 4's own 2x2 run by `experiments/steering/frustration/build_directions.py`; its `about` key describes every entry. The paper steers the thinking along `steer['v_new']`, the planner axis, at the output of block `steer_layer` (30). A dose `d` adds `d * steer_unit * v`; `steer_unit` matches the dose to Qwen3-32B's, so dose 1 moves the thinking as many standard deviations along the axis as Qwen3-32B's dose 0.90. The file also holds `steer['pers1']` and `steer['pers2']` (random control directions inside the persona space), `cap_dirs['v_new']` and `cap_levels['v_new']` (the planner axis and its p25 / p10 / p1 levels at each block of `cap_layers`, 43-50) and `read` (the answer assistant axis and `v_new` at block 30, used only for read-outs).
