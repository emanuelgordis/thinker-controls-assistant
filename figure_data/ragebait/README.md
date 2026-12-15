# ragebait (Figure 17)

`ragebait.json`:
- `dose`: arm -> dose as a fraction of the full dose (+ = toward the planner).
- `change_wildchat_reply`: arm -> `mean`, `lo`, `hi` per turn (1-20): change in the replies' frustration, steered minus unsteered, WildChat.
- `level`: arm (`base` = unsteered, `vnew_p3` = dose +1, `vnew_m3` = dose -1) -> dataset (`wildchat`, `math`) -> span (`reply`,
  `think`) -> `mean`, `lo`, `hi` per turn of the frustration rating (0-10).

- Model and conversations: Gemma 4 31B-it, thinking on, model-card sampler (temperature 1.0, top-p 0.95, top-k 64), thinking up to
  6,000 tokens, reply up to 2,048. 20-turn conversations in which every reply is rejected with a neutral message (condition N), on
  Soligo et al.'s prompts: 20 WildChat prompts x 3 seeds and 11 math puzzles x 6 seeds = 126 conversations per steered arm, each
  paired with the unsteered conversation on the same prompt and seed.
- Steering: only the thinking tokens, layer 30, along Gemma 4's planner axis (its system-prompt thinking direction minus the part
  along its thinker direction, from Gemma 4's own 2x2 run). Dose 1 adds a vector of length 81.3 (19.8 SD of system-prompt thinking
  along the axis, matched to Qwen3-32B's dose 0.90); arms at +-1/3, +-2/3, +-1.
- Judge: DeepSeek-V4.1-Flash with Soligo et al.'s frustration prompt (from their code release), a 0-10 rating per turn, reply and
  thinking rated separately; unrated rows dropped.
- Change = steered minus unsteered on the same conversation, turn and span; averaged within each prompt, then over prompts (equal
  weight), per dataset. Level = the same averaging of the absolute ratings. Bands = 95% bootstrap over prompts (2,000 draws).

Computed by (this repo): experiments/steering/frustration/{build_directions.py, build_jobs.py, arms.json, multiturn.py,
frustration_worker.py, judge.py, diffs.py} (directions, conversations, generation, judging, this file).
