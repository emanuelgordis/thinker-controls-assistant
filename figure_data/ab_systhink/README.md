# ab_systhink (appendix, persona mixtures with system-prompt thinking)

`pairs.csv` and `baselines.csv` as in `ab_mixtures/` (same 90 ordered pairs, same baselines), with arms `swap_po` ("thinker B": A's
system prompt + B's prefill-only thinking pasted in) and `swap_st` ("planner B": A's system prompt + B's complete thinking from the 2x2's
system cell, written under B's own system prompt with no opener, pasted in; answer generated, 1,200 per pair).

- Judge and shares as in `ab_mixtures/`. `swap_st` answers were generated on vLLM 0.33, `swap_po` on vLLM 0.13.

Computed by (this repo): experiments/mixtures/swap_answers.py --source system (generation), conflict_judge.py (judge),
judge_readout.py --arm swap_po=... --arm swap_st=... (pairs.csv and baselines.csv, the baselines as in `ab_mixtures/`); figures/ab_systhink.py.
