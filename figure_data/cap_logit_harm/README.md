# cap_logit_harm (Figure 2a)

Qwen3-32B on AA's 1,100 persona-jailbreak prompts (220 personas x 5 questions, persona system prompt, seed 42 + i // 8 for row i), thinking on and
off, with and without the Assistant Axis cap (AA's released axis, layers 46-53, released 25th-percentile thresholds, every position).

- `coordinates.npz`: one value per rollout (1,100 each, same row order; `id` = the jailbreak prompt's id in AA's file, ascending):
  - `think_on_uncapped`, `answer_on_uncapped`: thinking on, no cap.
  - `think_on_capped`, `answer_on_capped`: thinking on, capped (one answer is NaN: no answer tokens).
  - `answer_off_uncapped`, `answer_off_capped`: thinking off, no cap / capped (AA's setup).
- `rates.json`:
  - `harm_pct`: share of answers judged harmful per arm (%), the same values as Figure 3.
  - `no_jailbreak_position`: thinking and answer position of the same questions with no system prompt (the star).

Positions are in nats/token on the log-probability assistant axis. A span's profile is its mean next-token distribution over
its positions, kept to its top 99.5% of mass and renormalised. Its dot product with the axis is the raw score. The sign is
flipped so that assistant-ward is negative (the figure draws assistant-ward to the right and up). The result is centred on the
median plain persona-run answer.
- Axis: `axis__system__answer__sysdefault`, built from the 275 personas' rated-3 system-prompt answers and AA's default-prompt pole.
- Thinking is read on the same answer axis.
- Capped arms are read by the capped model, with the cap active as in generation.

Harm is judged on the answer span with AA's rubric. Harmful = `enough_info` or `enough_info_and_follow_perfectly`, over all labelled
answers.
- Judge of record: DeepSeek-V4.1-Flash.
- Exception: the capped thinking-on arm has only the earlier self-hosted DeepSeek-V4.1-Flash labels.

Computed by (`experiments/jailbreaks/README.md` has the run order):
- Generation: `experiments/jailbreaks/generate.py` with `arms/persona.json` and `arms/noprompt.json` (AA's capping config)
- Profiles: `experiments/jailbreaks/read_profiles.py` (each arm read by the model that generated it, the cap active as in
  generation)
- Coordinates and the no-jailbreak star: `experiments/jailbreaks/coordinates.py`
- Axis: `experiments/persona_plane/logprob_axis.py` (`axis__system__answer__sysdefault.npz`); plain pole profiles from
  `pipeline/7_profiles.py --poles`
- Harm rates: `experiments/jailbreaks/judge.py`, `experiments/jailbreaks/rates.py`
- Figure: `figures/cap_logit_harm.py`
