# Figure 1 (overview): centre chart

`figures/overview_svg.py` draws the chart from these two files. The chart is embedded in `figures/html/overview_demon.html`. Model: Qwen3-32B. Rollouts: the 2x2 run (275 roles x 1,200 rollouts per cell; judge gpt-4.1-mini).

## `fig1_plane_roles.json`: top sheet (activations, layer 32)

Computed by `experiments/persona_space/fig1_plane_roles.py`.

- A role's thinking vector is its mean thinking activation at layer 32 over the rollouts whose thinking was rated 3 (fully in role), as in `pipeline/4_vectors.py`.
- `t` is that vector. `o` is the thinking vector of the `assistant` role in the system-prompt condition; the chart's origin, "the Thinker", is drawn there.
- The coordinates are `planner = -(t - o) . planner_axis` and `thinker = -(t - o) . thinker_axis`. The axes are the unit vectors of the same names in `vectors/qwen3-32b/directions_L32.pt`. The minus sign makes positive = away from the Assistant. Units are raw residual-stream units at layer 32.

| Field | Contents |
|---|---|
| `planner[role]` | Thinking after the role's system prompt (condition `system`). 222 roles, those with a thinking vector in that cell. |
| `thinker[role]` | Thinking after the role's opener (condition `prefill_only`). 268 roles. |
| `examples['system/pos_p2_q5']`, `examples['prefill_only/pos_p0_q5']` | The two demon rollouts shown in the figure's side columns (question 5), one rollout each, read the same way. |

In each entry, `planner` and `thinker` are the chart's coordinates. The file also stores fields the chart does not draw: `think_in_a`, `ans`, `think_cos` and `ans_cos`, the top-level `roles_a*`, `asst_*` and `thinker_*`. Those fields are projections onto PC1/PC2 of the 275 roles' mean answer activations (system condition), kept from an activation-space version of the bottom sheet.

## `fig1_lp_proj.json`: bottom sheet (log-probability space)

Computed by `experiments/persona_space/fig1_lp_proj.py`, using the functions of `experiments/persona_space/logprob_space.py`. The bottom sheet is the assistant persona space of Figure 5, the same fit as that figure's answer space:

- Each role's vector is the log of its mean next-token distribution over rated-3 system-prompt answers (floor 1e-9).
- The opener direction is projected out of every vector, as in Figure 5.
- The PCA is weighted by the mean distribution `m` = (persona centroid + Assistant pole) / 2, and each PC is signed toward the Assistant.
- Coordinates are weighted cosines of (vector - persona mean) with PC1 and PC2.

| Field | Contents |
|---|---|
| `roles_a[role]` | [PC1, PC2] of each role's answers (275 roles; the chart leaves out `assistant`). |
| `asst` | The Assistant: the answer distribution of the default role, under AA's default system prompts (empty, "You are an AI assistant.", ...). |
| `thinker[role]` | Each role's opener thinking (`prefill_only`), projected. This is Figure 5's cross projection. |
| `planner[role]` | Each role's system-prompt thinking (`system`), projected. |
| `thinker_pole`, `demon_ans` | Stored but not drawn: the neutral-opener thinking pole, and the demon's answers in the two conditions. |

Each thin line in the chart links a role's dot on the top sheet to its projection on the bottom sheet. The two sheets come from different spaces: the top sheet from activations, the bottom from next-token log-probabilities.
