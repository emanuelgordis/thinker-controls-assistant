# ab_mixtures (appendix, persona mixtures with prefill thinking)

`pairs.csv`, per arm (`kind`) and ordered pair (A = system-prompt persona, B = prefill persona): share of the pair's rollouts scored 3
for each reading: `think_as_sys` / `think_as_prefill` (thinking under A's / B's rubric), `answer_as_sys` / `answer_as_prefill`.
`baselines.csv`, per pair, the readings with one persona only: B's prefill-only thinking scored 3 under A's rubric (`think_B_scored_3_as_A`
of `think_B_n`) and under B's (`think_B_as_B`, share); A's system-prompt answers scored 3 under A's rubric (`answer_A_as_A`, share) and
under B's (`answer_A_scored_3_as_B` of `answer_A_n`). The figure's baseline is the median over the 90 pairs.

- Pairs: 90 ordered pairs of 30 personas chosen so that each rubric rarely gives 3 to the other persona's text. Qwen3-32B, the 2x2
  protocol, 1,200 rollouts per arm and pair.
- Arms: `conflict` ("mixed thinking"): A's system prompt + B's opener prefilled, the model writes the thinking and the answer.
  `swap_po` ("thinker B"): A's system prompt + B's complete prefill-only thinking from the 2x2 pasted in, answer generated.
- Judge: the frozen persona rubrics with gpt-4.1-mini, thinking and answer scored separately, the opener stripped from the thinking.
- Baselines: B's thinking under A's rubric and A's answers under B's rubric: fresh cross-rubric scores of the 2x2's stored texts
  (odd questions, 120 per pair); under the persona's own rubric: the 2x2's scores (prefill-only thinking; system-cell answers).

Computed by (this repo): experiments/mixtures/select_pairs.py (the 90 pairs and the cross-rubric scores of the baselines),
conflict_cell.py and swap_answers.py --source prefill_only (generation), conflict_judge.py (judge), judge_readout.py (pairs.csv and
baselines.csv); figures/ab_mixtures.py (medians, figure).
