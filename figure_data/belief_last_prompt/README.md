# belief_last_prompt (appendix, last-prompt-token state)

`map_match.json`: `map_match_answers`, `map_match_thinking` (64 values, one per layer), `words_answers`, `words_thinking`,
`split_half_ceiling`. `pc1_prediction.json`: `layer` (46), `roles` (275), `pc1_measured`, `pc1_predicted` (per role), `r2`.

- Cells: Qwen3-32B, the 2x2's system cell (275 personas x 5 system prompts x 240 questions).
- State: each persona's mean residual stream at the last prompt token, estimated separately from even- and odd-question prompts,
  centred on the mean over personas.
- Persona maps: each persona's mean next-token distribution (probability over the vocabulary) over its answers rated 3 (answers' map)
  or over its system-prompt thinking rated 2 or 3 (thinking's map), again per question half.
- Map match: linear CKA between the 275 states and the 275 distributions, cross-half (state from one half against the map from the
  other, both pairings averaged). Ceiling: CKA between the map's two halves. Words alone: the prompt's bag of words (system prompt +
  question) in place of the state.
- PC1 prediction: answer-map PC1 (PCA of the per-persona answer distributions), predicted from the layer-46 state by ridge regression
  with 5-fold held-out personas (alpha by inner cross-validation; each half's state predicts the other half's PC1, averaged); R^2 on the
  held-out predictions.

Computed by (this repo): pipeline/7_profiles.py (per-rollout profiles), experiments/mixtures/prompt_states.py (states),
belief_map.py (map match, ceiling, words) and belief_map_export.py (this folder's files, including the PC1 prediction).
