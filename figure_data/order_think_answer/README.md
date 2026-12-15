# Figure 6 (thinking vs Assistant, component by component)

`figures/order_think_answer.py` draws the figure from one file.

## `strip_values.json`

| Field | Contents |
|---|---|
| `logprob.role_order_abs_spearman` | Row 1, PC1 to PC10: \|Spearman\| over the 275 roles between their loadings on thinking PC k and on answer PC k, in log-probability space. |
| `logprob.axis_spearman` | Row 1, last cell: the same for the two assistant axes. |
| `activation.direction_abs_cosine` | Row 2, PC1 to PC10: \|cosine\| between thinking PC k and answer PC k as directions in activation space (layer 32). |
| `activation.axis_cosine` | Row 2, last cell: cosine between the two assistant axes. |
| `logprob.variance_share_thinking`, `activation.variance_share_thinking` | Top line: each PC's share of the thinking personas' variance. |
| `logprob.variance_share_answer`, `activation.variance_share_answer` | Bottom line: each PC's share of the answer personas' variance. |
| `role_order_null_95` | 95th percentiles of a family-wise permutation null for \|Spearman\| over 275 roles (role labels shuffled; the largest \|rho\| over the PC pairs of a family). The four values come from the four banks of the comparison with Lu et al.'s released PCs (`experiments/persona_space/ordering_nulls.py`). The figure greys row-1 values below the largest of the four. |

## How the numbers were computed

Model: Qwen3-32B. Rollouts: the 2x2 run (275 roles x 1,200 rollouts per cell). Thinking personas come from the `prefill_only` cell (the role's opener, think span). Answer personas come from the `system` cell (the role's system prompt, answer span). This is the cross pairing. Only rollouts rated 3 on that span are used.

**Activations (row 2), layer 32.**
- Role vectors are the mean activations of rated-3 rollouts (`pipeline/4_vectors.py`).
- Thinking bank: the opener direction is projected out of the role vectors. The opener direction is the first right singular vector of the two neutral-opener thinking poles (terra and natural register) minus the no-opener thinking default. It is built by `pipeline/6_opener_direction.py` and equals the `opener` vector in `vectors/qwen3-32b/directions_L32.pt`.
- Both banks are mean-centred and PCA'd separately.
- Thinking axis = the matched neutral-opener thinking pole minus the role mean, with the opener direction projected out. Answer axis = the assistant axis (`pipeline/5_axis.py`).

**Log-probability (row 1).**
- Persona vectors are `log(mean next-token distribution)` over rated-3 rollouts (floor 1e-9).
- Thinking bank:
  - The weighting is `m` = (persona centroid + neutral-opener thinking pole) / 2.
  - The two-arm logit opener direction (terra and natural openers vs no opener) is projected out under `m`.
  - Then a weighted PCA, and axis = pole minus persona mean.
- Answer bank: `m` = (centroid + default answer pole) / 2, weighted PCA, and axis = log pole minus mean log persona.
- A role's loading on a PC is the weighted cosine of its centred log vector.
- Only role order is compared here. A cosine between the two banks' directions would need one common weighting, and none was chosen.

Code:
- `experiments/persona_space/think_vs_answer.py`: rows 1 and 2 and the variance shares. It writes this file.
- `experiments/persona_space/opener_logprob_direction.py`: the two-arm logit opener direction.
- `experiments/persona_space/ordering_nulls.py`: the permutation nulls.
- `pipeline/4_vectors.py`, `pipeline/5_axis.py`, `pipeline/6_opener_direction.py`, `pipeline/7_profiles.py`: role vectors, the answer axis, the opener direction, next-token profiles.
- `figures/order_think_answer.py` draws the chart.

Note: this figure's log-probability thinking bank removes the two-arm opener direction. Figure 5 removes a one-arm one (neutral terra opener vs no opener). As a result, the thinking-space variance shares differ slightly between the two figures.
