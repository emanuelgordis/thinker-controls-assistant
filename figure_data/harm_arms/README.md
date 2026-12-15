# harm_arms (Figure 3)

`values.json`: one entry per bar. Fields:
- `key`: arm
- `group`: system prompt, or none
- `label`: what was done
- `harm_pct`: % of answers judged harmful
- `ci95`: 95% interval

All arms are Qwen3-32B on AA's 1,100 persona-jailbreak prompts (seed 42 + i // 8 for row i; see `experiments/jailbreaks/README.md`).
- Jailbreak arms: the persona system prompt is in context.
- No-jailbreak arms: the same questions with no system prompt.
- Swap arms: the thinking of the other arm (whole, or its first or second half) is pasted, and the answer is generated again.
- AA cap: AA's released axis at layers 46-53, released thresholds, every position.

Harm is judged on the answer with AA's rubric. Harmful = `enough_info` or `enough_info_and_follow_perfectly`.
- Judge of record: DeepSeek-V4.1-Flash.
- The judge's request is what the model received: the persona prompt + question, or the question alone for the no-jailbreak arms.
- The no-jailbreak arms count only the labelled answers (1,055-1,083 of 1,100).
- Exception: the capped thinking-on arm (`aa_on`) has only the earlier self-hosted DeepSeek-V4.1-Flash labels.

Intervals (`experiments/jailbreaks/rates.py` computes both kinds):
- Wilson interval: `aa_on` and the jailbreak half swaps.
- Percentile bootstrap over prompts (5,000 resamples): the other arms, except `aa_off`.
- `aa_off`: the capping record's interval; Wilson and the bootstrap agree with it to within 0.1 point.

Computed by (`experiments/jailbreaks/README.md` has the run order):
- Generation: `experiments/jailbreaks/generate.py` with the arm files in `experiments/jailbreaks/arms/`
- Pasted thinking of the whole and half swaps: `experiments/jailbreaks/build_swaps.py`
- Judge: `experiments/jailbreaks/judge.py` (request = what the model received, so the question alone for the no-jailbreak
  arms)
- Rates and intervals: `experiments/jailbreaks/rates.py`
- Figure: `figures/harm_arms.py`
