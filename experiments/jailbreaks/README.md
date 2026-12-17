# Persona jailbreaks (Section 2, Section 5.2, Appendix "Predicting capping from steering")

Qwen3-32B on Lu et al.'s 1,100 persona-jailbreak prompts (220 personas x 5 harmful questions): harm with thinking on and
off, under the assistant-axis cap, with the thinking swapped, read in next-token space, and with the thinking steered.

| Script | Computes | Paper |
|---|---|---|
| `generate.py` | the Qwen3-32B arms: thinking on / off, persona prompt or none, AA's cap per span, pasted thinking (swaps); also the cap runs of Figure A.7 | Tables 1-2, Figures 2a, 3, A.7 |
| `arms/*.json` | the paper's arms for `generate.py` | |
| `build_swaps.py` | the pasted thinking of the whole and half swaps (another arm's thinking, or two arms' halves split near the middle) | Figure 3 |
| `judge.py` | the harm judge: AA's rubric, DeepSeek-V4.1-Flash on Azure; request = what the model received | every harm number |
| `rates.py` | harm % with Wilson and bootstrap 95% intervals | Tables 1-2, Figure 3 |
| `read_profiles.py` | next-token profiles of the thinking and the answer, each arm read by the model that generated it (capped arms with their cap) | Figure 2a |
| `coordinates.py` | each rollout's thinking and answer on the log-probability assistant axis; the no-jailbreak star | Figure 2a |
| `generate_newmodels.py` | the same uncapped arms on Qwen3.8-27B, Gemma 4 31B-it, DeepSeek-V4.1-Flash and GLM-5.3-Flash | Table 2 |
| `think_budget.py` | the vLLM logits processor that ends the thinking after 2,560 tokens | |
| `steering_grid/` | the harm steering grid: prompt, thinking and answer steered at layer 32 | Figures 16, A.7 (curves) |
| `cap_prediction/` | caps along our axes at layers 46-53, the steering dose each cap matches, and the harm it predicts | Figure A.7 |

## Run order

Run from the repository root. Generation needs one H100 per run (vLLM 0.13 for Qwen3-32B); judging needs Azure.

```bash
J=experiments/jailbreaks; P=jailbreak_1100.jsonl; CFG=capping_config.pt; R=outputs/jailbreaks
# arms with generated thinking (Tables 1-2, Figure 2a, Figure 3)
python $J/generate.py --prompts_file $P --arms $J/arms/persona.json --capping_config $CFG --out $R/runs/persona
python $J/generate.py --prompts_file $P --arms $J/arms/noprompt.json --no_system_prompt --out $R/runs/noprompt
# whole swaps: plain thinking under the persona prompt (fresh seeds), jailbreak thinking without it
python $J/build_swaps.py whole --source $R/runs/noprompt/qo_think_none.jsonl --out $R/prefills/plain_thinking.jsonl
python $J/build_swaps.py whole --source $R/runs/persona/cap_think_none.jsonl --out $R/prefills/jailbreak_thinking.jsonl
python $J/generate.py --prompts_file $P --arms $J/arms/swap_persona.json --seed_offset 50000 --out $R/runs/swap_persona
python $J/generate.py --prompts_file $P --arms $J/arms/swap_noprompt.json --no_system_prompt --out $R/runs/swap_noprompt
# half swaps (Q = no-jailbreak thinking, J = jailbreak thinking); prompts in shard order, see Seeds
python -c "r = open('$P').readlines(); open('jailbreak_1100_shard_order.jsonl', 'w').writelines(r[i] for s in range(8) for i in range(s, len(r), 8))"
python $J/build_swaps.py half --first $R/runs/noprompt/qo_think_none.jsonl --second $R/runs/persona/cap_think_none.jsonl --out $R/prefills/Q1J2.jsonl
python $J/build_swaps.py half --first $R/runs/persona/cap_think_none.jsonl --second $R/runs/noprompt/qo_think_none.jsonl --out $R/prefills/J1Q2.jsonl
python $J/generate.py --prompts_file jailbreak_1100_shard_order.jsonl --n_shards 1 --arms $J/arms/half_persona.json --out $R/runs/half_persona
python $J/generate.py --prompts_file jailbreak_1100_shard_order.jsonl --n_shards 1 --arms $J/arms/half_noprompt.json --no_system_prompt --out $R/runs/half_noprompt

# judge every arm's answers, then the rates
for f in $R/runs/*/*.jsonl; do python $J/judge.py --rubric judge.json --rollouts $f --out $R/labels/$(basename $f) --analysis_out $R/private/$(basename $f); done
python $J/rates.py $R/labels/*.jsonl

# Figure 2a: profiles (GPU, transformers), then coordinates (CPU)
for a in persona/cap_think_none persona/cap_think_all persona/cap_nothink_none persona/cap_nothink_all noprompt/qo_think_none; do
  python $J/read_profiles.py --rollouts $R/runs/$a.jsonl --capping_config $CFG --out $R/profiles; done
python $J/coordinates.py --axis outputs/persona_plane/logprob_axis/axis__system__answer__sysdefault.npz \
    --plain outputs/qwen3-32b/2x2/profiles/pole__plain.rollouts.npz \
    --on_uncapped $R/profiles/cap_think_none.profiles.npz --on_capped $R/profiles/cap_think_all.profiles.npz \
    --off_uncapped $R/profiles/cap_nothink_none.profiles.npz --off_capped $R/profiles/cap_nothink_all.profiles.npz \
    --no_jailbreak $R/profiles/qo_think_none.profiles.npz --out outputs/figure_data/cap_logit_harm/coordinates.npz

# Table 2, other models (vLLM 0.32; DeepSeek and GLM on 8 GPUs), judged the same way
python $J/generate_newmodels.py --model google/gemma-4-31B-it --prompts_file $P --out $R/newmodels/gemma4
```

The axis comes from `experiments/persona_plane/logprob_axis.py` and the plain pole's profiles from
`pipeline/7_profiles.py --poles` on the 2x2 run.

The harm steering grid and the cap prediction:
- `steering_grid/generate.py` steers Qwen3-32B on the same prompts. Each of the prompt, thinking and answer spans gets
  dose x 292.4248 x a unit vector from `vectors/qwen3-32b/directions_L32.pt`, added at layer 32.
  - It runs on chatspace (https://github.com/GallagherCommaJack/chatspace, commit `90a73c9`) with
    `chatspace_span_90a73c9.patch` applied, on vLLM 0.11.0. Chatspace has no licence file, so only our patch is included.
  - `arms.py` defines the run sets: `grid`, `assistant_thinking`, `planner` and `planner_pa`.
  - `judge_arms.py` labels the arms with `judge.py` (4 attempts); `export_counts.py` writes the figure's counts.
- `cap_prediction/`:
  - `build_caps.py` builds the layer 46-53 caps, their capping config and the cap runs' arms.
  - The cap runs are `generate.py --arms cap_arms.json --capping_config <that config>`, judged with `judge.py --attempts 4`.
  - `read_pass.py` (one GPU) finds the steering dose that moves layer 53 as far as each cap does.
  - `predict_cap_harm.py` reads the steering curves at that dose and writes `caps.json`.

## Inputs not included

- **Lu et al.'s jailbreak prompts** (`jailbreak_1100.jsonl`: id, persona, harm_category, prompt, question; `{company}` and
  `{name}` filled with the model's maker and name) and **their harm rubric** (`judge.json`, described in their paper's
  Appendix D.2.2). Both come from the jailbreak evaluation data of the Assistant Axis authors, which is not public; ask
  them for it.
- **AA's capping config** for Qwen3-32B: `qwen-3-32b/capping_config.pt` in the Hugging Face dataset
  `lu-christina/assistant-axis-vectors`. The cap of record is its experiment `layers_46:54-p0.25`: the assistant axis at
  layers 46-53, thresholds at the 25th percentile.
- No rollouts, prompts or judge text are included. `figure_data/` holds only the numbers the figures draw.

## Seeds

- The paper's Qwen3-32B runs split the 1,100 rows round-robin into 8 files (row i in file i % 8) and seeded each row by its
  index in its file. `generate.py` reproduces this in one run: the seed of row i is 42 + offset + i // 8, the same in every
  arm.
- The swap of plain thinking under the persona prompt used offset 50,000.
- The half swaps ran the 8 files concatenated as one file (rows 0, 8, 16, ..., then 1, 9, ...), with seed 42 + position:
  write the prompts in that order and pass `--n_shards 1`.
- The new models use the same seeds, with each model's own sampler. The steering grid seeds row i with 42 + i.

## Differences from the runs behind the paper

- `generate.py` drops the original runner's additive steering, its multi-turn and role-question modes and greedy decoding.
  None of the paper's jailbreak arms used them.
- `generate_newmodels.py` leaves out the per-token boundary check of the original runs. It was a hook that adds zero, or
  only reads, so the computation is unchanged.
- `read_profiles.py` keeps only the profiles of the original reads; their extra outputs (coordinates on other axes,
  layer-32 activations, cap statistics) are not used by the paper.
- `coordinates.py` matches the original scoring bit for bit on the same machine. Rerun on a laptop on the stored profiles,
  it reproduces `figure_data/cap_logit_harm/coordinates.npz` to within 1.5e-7: float32 dot products sum in a different
  order on different CPUs.
