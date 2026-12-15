# Figure 5 (persona spaces in log-probability space)

`figures/persona_space.py` draws the figure from one file.

## `persona_space_values.json`

There are two top-level keys, `answer` and `thinking`, one per persona space. Each holds:

| Field | Contents |
|---|---|
| `condition`, `span` | The space's own personas. Answer space: `system` / `answer` (rollouts with the role's system prompt). Thinking space: `prefill_only` / `think` (rollouts with the role's opener). |
| `cross_space`, `cross_condition`, `cross_span` | The other space, whose personas are projected onto this space's directions. |
| `roles` | The 275 roles, in the order of every list below. |
| `explained` | Share of persona variance on PC1, PC2 and PC3. |
| `components` | Four entries: `PC1`, `PC2`, `PC3`, `assistant_axis`. Each has `values` (the 275 personas' loadings), `cross_values` (the other space's 275 personas on the same direction), `default` (this space's default) and `cross_default` (the other space's default). |

All loadings are weighted cosines, between -1 and 1.

## How the numbers were computed

Model: Qwen3-32B. Rollouts: the 2x2 run (275 roles x 1,200 rollouts per cell; judge gpt-4.1-mini, think and answer spans scored separately).

1. **Profiles.** Each rollout is read again with teacher forcing. A span's profile is the mean of the full next-token distribution over the span's tokens. The think span starts after the opener, so the opener's own tokens are not counted. Code: `pipeline/7_profiles.py`.
2. **Persona vectors.** A role's persona vector is `log(mean profile)` (floor 1e-9) over its rollouts rated 3 (fully in role) on that span. A role needs at least 50 such rollouts. Loader: `load_sums` / `prof` of `experiments/persona_plane/logit_coords.py`.
3. **Defaults.** Each default is the profile over all of the default role's rollouts.
   - Answer space: the default role under the default system prompts (`sysdefault`), "the Assistant".
   - Thinking space: the default role's thinking after a neutral opener (the matched pole `prefilled`), "the Thinker".
4. **Opener direction removed.**
   - `G_N = clip(log prefilled - log plain, +-10)`, where `plain` is the default role's thinking with no opener.
   - `G_N` is projected out of every log vector of both spaces, and out of both defaults, before centring.
   - Projection uses the weighted inner product `<a, b>_m = sum(m * a * b)`.
5. **Weighted PCA**, fitted on each space's own 275 personas:
   - `m` = (mean persona profile + the space's default profile) / 2, normalised.
   - The fit is the SVD of the centred log vectors times `sqrt(m)`.
   - Each PC is signed so that the space's default loads positively.
6. **Assistant axis** = the space's default minus its persona mean.
7. **Coordinates.** Every loading is the weighted cosine between (vector - this space's persona mean) and the direction. Cross personas and the cross default are centred on this space's mean too.

Code: `experiments/persona_space/logprob_space.py` computes every number and writes this file. `figures/persona_space.py` draws it.

The numbers are the paper run's values at full float precision. Running `logprob_space.py` again on the paper's profiles on another machine gives the same numbers to within 4e-7, because the computation is in float32.
