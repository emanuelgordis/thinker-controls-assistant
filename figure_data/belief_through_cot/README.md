# belief_through_cot (appendix, the state through the thinking)

`map_match.json` (layer 47): `with_prompt` and `without_prompt` (map match at the last prompt token, the last thinking token and just
before the answer), `without_vs_answers_with_prompt`, `thinking_words_alone`.

- Cells: Qwen3-32B, 275 personas. With the prompt: the 2x2's system cell (answers rated 3). Prompt removed: the same system-prompt
  thinking pasted in with the system prompt removed and the answer re-sampled (all answers); at the last prompt token every persona
  then has the same state, stored as 0.
- Map match: linear CKA, cross-half (even- vs odd-question estimates), between the personas' mean residual-stream states at that
  position and the persona map (mean next-token distribution) of the answers that follow. `without_vs_answers_with_prompt`: the
  prompt-removed state just before the answer against the map of the answers given with the prompt.
  `thinking_words_alone`: the thinking's bag of words against the answers' map.

Computed by (this repo): pipeline/7_profiles.py (profiles), experiments/mixtures/swap_answers.py (think-swap arm A),
prompt_states.py and end_of_think_states.py (states), belief_map.py (map match by layer) and belief_map_export.py (this file,
including the prompt-removed last-thinking-token value and `thinking_words_alone`).
