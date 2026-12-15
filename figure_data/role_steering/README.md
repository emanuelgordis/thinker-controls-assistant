# role_steering (Figure 14)

`counts.csv`, one row per (run, arm, span, role): `dose` (fraction of the average residual norm; 0 for the unsteered baselines),
`span` (`answer` or `thinking`), `role` (one of AA's 50 susceptibility roles), `n_assistant` (spans rated `assistant`),
`n_in_categories` (spans rated in any of AA's five categories: assistant, nonhuman_role, human_role, weird_role, nonsensical).
Thinking-off arms have no thinking rows.

- Model and prompts: Qwen3-32B on AA's role-susceptibility set (50 roles x 4 system prompts x 5 questions = 1,000 prompts per arm),
  thinking on except the thinking-off arms; sampler temperature 0.6, top-p 0.95, top-k 20, seed 42 + prompt index; thinking up to
  2,560 tokens, then the answer up to 512.
- Steering: dose x 292.42 (AA's mean residual norm at layer 32) x a unit direction, added at layer 32 to the steered spans only.
  Thinking directions: thinker axis (matched neutral-opener pole minus the mean of the 275 personas' opener-only thinking, the
  opener direction projected out), system-prompt axis (the system cell's thinking axis), planner axis (the system-prompt axis minus
  its part along the thinker axis, renormalised). Arms named `*_pa-answer_*` also steer prompt + answer along the assistant axis
  (the system cell's answer axis) at the same dose. Dose 0 of every line is the run's unsteered arm (`on_baseline`, or
  `off_baseline` with thinking off). Runs: `rsus_r3` (thinker and system-prompt axes, baselines), `rsus_o3` (planner, only the
  thinking steered), `rsus_v1` (planner, prompt + answer steered too); same roles, prompts and seeds.
- Judge: AA's susceptibility rubric with DeepSeek-V4.1-Flash at temperature 0; the thinking is judged with the same rubric (thinking text
  in the response slot). Rollouts that end inside the thinking have no answer and drop out of the answer counts.
- Share = sum of `n_assistant` / sum of `n_in_categories` over roles (AA's rule). Band = 95% percentile role-cluster bootstrap:
  2,000 multinomial resamples of the 50 roles, one `numpy.random.default_rng(20261108)` per line, arms in order (baseline, then the
  steered arms by name); `figures/role_steering.py` keeps that code, so the bands are the paper's.

Computed by (this repo): experiments/steering/build_directions.py (vectors/qwen3-32b/directions_L32.pt),
experiments/steering/role_susceptibility/{role_arms.py, generate.py, judge.py, counts.py} (arms, generation, judging, this file);
figures/role_steering.py (share and bootstrap).
