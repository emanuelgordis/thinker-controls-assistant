# Figure 7 (whose "I" is it?)

`figures/pronouns.py` draws the figure from one file. That file holds only cluster members, token counts and summary numbers; it has no rollout text.

## `pronoun_clusters2.json`

| Field | Contents |
|---|---|
| `clusters[name]` | The roles in each of six clusters: three human, three non-human. "other human roles" is every role not in the other five. |
| `n` | Number of pronoun tokens kept per span and pronoun (`think-I`, `answer-I`, `think-you`, `answer-you`). |
| `cluster_z[name][span-pronoun]` | [mean, 95% CI low, 95% CI high] of the cluster's mean z-score. The figure draws `think-I` and `answer-I`. |
| `diff_think_minus_answer[name]` | The thinking minus answering difference for `I` and `you`, as [mean, low, high]. Not drawn. |

## How the numbers were computed

Model: Qwen3-32B, layer 32.

1. **Tokens.**
   - The rollouts are unsteered default rollouts: no system prompt, no prefill, thinking on. There are 300 of them (the first 60 extraction questions x 5 samples), the unsteered arm of a steering run that generated in two phases with transformers (thinking, then the answer). They are not included in this repo.
   - Every "I" and "you" token is taken from both the thinking and the answer, with its layer-32 residual state.
   - Tokens inside quotes, markdown-italic example lines, or after an example introducer ("for example", "say", ...) are removed. This heuristic was checked against 400 hand-labelled tokens.
2. **Persona directions.**
   - The 275 thinking persona vectors are the rated-3 `prefill_only` thinking means of the 2x2 run.
   - They are centred on their mean, and the opener direction is projected out.
   - Each is normalised to a unit direction.
3. **z-score.**
   - Each token's centred, opener-removed state is projected on each persona direction.
   - The projection is z-scored against the projections of the other 274 personas' vectors on that direction.
   - The z-scores are averaged over the personas of a cluster, then over tokens.
4. **CIs**: a cluster bootstrap over questions, 95%.

Code:
- `experiments/persona_space/pronoun_states.py`: token positions, layer-32 states and the quote filter.
- `experiments/persona_space/pronoun_clusters.py`: z-scores, clusters and CIs. It writes this file.
- `figures/pronouns.py` draws the figure.

The answering "I" is rare once quoted and example uses are removed: 56 tokens, against 2,593 in thinking. Its CIs are correspondingly wide.
