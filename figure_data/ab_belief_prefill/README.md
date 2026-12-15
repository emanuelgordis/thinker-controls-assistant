# ab_belief_prefill (appendix, belief and state of the prefill persona mixtures)

`belief_state.json`: `points[<span>/<set>]` = per pair (A, B): `belief` (and for the thinking `state`) as weights (A, B, the
Assistant); sets `think/mixed`, `think/swap`, `answer/mixed`, `answer/swap`, `answer/A_alone`. `think_B_prefill_alone_median_belief`:
median belief of B's prefill-only thinking. `think_r_state_belief_B`: Pearson r of B's share of the state with B's share of the belief
over the 90 pairs, per arm. `layer`: 47.

- Sets (Qwen3-32B, the 90 ordered pairs of `ab_mixtures/`): mixed (A's system prompt + B's opener, the model writes its thinking),
  swap ("thinker B": A's prompt + B's prefill-only thinking pasted in), A alone (A's system-cell rollouts).
- Belief: the weights of the mixture of three reference next-token distributions that best reproduces the set's mean next-token
  distribution (minimum KL, EM), cross-fitted by prompt variant (references from the other four variants; mean of the five fits).
  Thinking references: A's and B's prefill-only thinking rated 3; the Assistant = thinking after the neutral openers with no system
  prompt. Answer references: A's and B's system-cell answers rated 3; the Assistant = plain answers (no system prompt, no prefill).
- State: the point of the triangle of the references' mean residual-stream states (layer 47, question-balanced) closest to the set's
  mean state. Same A and B corners as the belief; the Assistant corners differ: for the thinking, plain thinking (the 2x2's
  prefill_only/default: no system prompt and no opener), not the thinking after the neutral openers; for the answers, the default
  pole's answers (the 2x2's system cell with the empty and generic-assistant system prompts).

Computed by (this repo): experiments/mixtures/conflict_cell.py and swap_answers.py --source prefill_only (generation),
pipeline/7_profiles.py --kind conf / swap (next-token profiles), pipeline/2_activations.py (layer-47 states),
experiments/mixtures/belief.py (belief), state.py (state) and belief_export.py (this file).
