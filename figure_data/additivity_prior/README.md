# additivity_prior (appendix, additivity of persona and Assistant prior)

`pairs.csv`, per ordered pair (A, B; the 90 pairs of `ab_mixtures/`): the Assistant's share of the answers' belief in each cell
(`plain_S` neither cue, `prompt_S` A's system prompt only, `thinking_S` B's thinking only, `both_S` both); A's and B's shares with both
cues (`both_A`, `both_B`) and as predicted by adding log-odds (`predicted_A`, `predicted_B`).

- Cells (Qwen3-32B, the same thinking text per question in all four): neither (no system prompt, plain thinking); A's system prompt
  with the same plain thinking pasted in; B's system-prompt thinking pasted in with no system prompt; A's system prompt + B's
  system-prompt thinking pasted in.
- Belief: minimum-KL weights (A, B, the Assistant) of the mixture of three references that best reproduces the cell's question-balanced
  mean next-token distribution of the answers; references = A's, B's and the Assistant persona's system-cell answers rated 3, from the
  other four prompt variants (cross-fitted by variant). Prediction per variant: weights proportional to prompt-only x thinking-only /
  neither, renormalised. Every column is the mean over the five prompt variants.

Computed by (this repo): experiments/mixtures/swap_answers.py (think-swap arms A and B and swap_st, the three pasted cells),
pipeline/7_profiles.py (profiles), experiments/mixtures/additivity.py (per-variant fits and this table);
experiments/mixtures/additivity_checks.py (the checks quoted in the text: held-out Assistant answers, length-matched and random
question sets).
