# ab_belief (Figure 13)

`ab_belief_points.json`
- `points[arm]`: one entry per persona pair (90 pairs), with fields `A`, `B`, `belief` (weights A, B, Assistant) and `state`
  (weights A, B, Assistant). Arms, all under A's system prompt:
  - `A_alone`: A's own thinking.
  - `swap`: B's stored prefill thinking pasted in, answer re-sampled.
  - `swap_st`: B's stored system-prompt thinking pasted in, answer re-sampled.
- `r_B_state_vs_belief`: the correlation over pairs of B's weight in the state with B's weight in the belief (`swap`, `swap_st`).
- `layer`: the layer of the state (47).
- `median_belief_residual_nats`: median over pairs of KL(answers || fitted mixture), quoted in the text. Not drawn.

How the numbers were computed (Qwen3-32B; the 90 low-judge-floor A/B pairs; about 1,200 answers per pair and arm):
- belief:
  - The weights on the simplex that minimise KL(q || w_A theta_A + w_B theta_B + w_0 theta_0), fitted by EM.
  - q is the arm's question-balanced mean next-token distribution over its answers.
  - Corners: theta_A and theta_B are A's and B's system-prompt answers rated fully in role; theta_0 is the plain answers (no system
    prompt).
  - Cross-fitted over the 5 prompt variants: the corners never contain the scored answers.
- state: the nearest point of the triangle spanned by the corners' mean layer-47 answer states, for the arm's mean layer-47 answer
  state. Corners: A's and B's rated system-prompt answers, and the default system prompts' answers.
- r: Pearson over the 90 pairs.

Scripts (this repo):
- experiments/mixtures/conflict_cell.py, experiments/mixtures/swap_answers.py (generation of the mixture and swap cells)
- pipeline/7_profiles.py (profiles; --kind conf / swap)
- pipeline/2_activations.py (layer-47 answer activations)
- belief, state and export: experiments/mixtures/ (the mixture analysis)
- figures/ab_belief.py (figure)
