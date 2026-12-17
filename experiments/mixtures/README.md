# Persona mixtures, pasted thinking and the model's belief

Paper: "Mixed belief states" (Figure 13), the extra units of Figure 12, and the appendix sections "Model belief and internal
representation", "Persona mixtures with prefill thinking", "Persona mixtures with system-prompt thinking" and "Additivity of
persona and Assistant prior".

Two personas meet in one rollout: A's system prompt with B's opener prefilled (the model writes its own thinking), or a
stored thinking block pasted under a system prompt (or none) with only the answer generated. Each set of rollouts is then
read three ways: the frozen persona judge under both personas' rubrics, a belief (the mixture of three reference
next-token distributions that best reproduces the set's mean next-token distribution) and a state (the nearest point of
the triangle of the references' mean layer-47 states). The belief-map scripts ask whether the personas' states and their
next-token distributions have the same geometry. Generation and the activation and profile passes need a GPU; every other
script runs on CPU.

| Script | Computes | Paper |
|---|---|---|
| `select_pairs.py` | the 90 ordered pairs (A, B) whose rubrics rarely give a 3 to the other persona's text; the cross-rubric scores behind the one-persona baselines | all mixture figures |
| `conflict_cell.py` | "mixed thinking": A's system prompt + B's opener, thinking and answer generated (GPU) | Figures 12, 13; appendix mixture figures |
| `swap_answers.py` | every paste-the-thinking, re-sample-the-answer arm (table below) (GPU; `--build` and `--self_check` on CPU) | Figures 12, 13; appendix |
| `conflict_judge.py` | each rollout's thinking and answer under A's and B's rubrics (gpt-4.1-mini, the frozen persona judge) | appendix mixture figures |
| `judge_readout.py` | per pair, the share scored 3 under each rubric; the one-persona baselines | `ab_mixtures`, `ab_systhink` |
| `belief.py` | belief weights (A, B, the Assistant) of each arm per pair, cross-fitted by prompt variant; KL residuals | Figure 13, `ab_belief_prefill`, mixed-belief appendix numbers |
| `state.py` | state weights at layer 47; correlation of the state's and the belief's B share over pairs | Figure 13, `ab_belief_prefill` |
| `belief_export.py` | `figure_data/ab_belief/ab_belief_points.json`, `figure_data/ab_belief_prefill/belief_state.json` | Figure 13, `ab_belief_prefill` |
| `additivity.py` | do A's system prompt and B's thinking add in log-odds: per-variant fits of four cells and the pair table | `additivity_prior` |
| `additivity_checks.py` | the checks quoted with it: the Assistant's share for held-out Assistant answers, the gap on length-matched questions and on random question sets of the same size; optionally that the four cells share their text slot by slot | additivity appendix text |
| `prompt_states.py` | each persona's state at the last prompt token, all layers (GPU) | `belief_last_prompt`, `belief_through_cot` |
| `end_of_think_states.py` | states at the last thinking token and just before the answer, with and without the system prompt (GPU) | `belief_through_cot` |
| `belief_map.py` | map match (cross-half CKA) between states and next-token distributions by layer; ceilings, bag of words, nulls, held-out maps, PC decoding | `belief_last_prompt`, `belief_through_cot` and the numbers quoted with them |
| `belief_map_export.py` | the two figures' files, the PC1 prediction, the prompt-removed last-thinking-token value, the thinking's own map against the answers' | `belief_last_prompt`, `belief_through_cot` |

## The pasted-thinking arms

`swap_answers.py` pastes a 2x2 rollout's stored thinking (up to its first `</think>`, opener included where there is one)
after the chat template and samples only the answer: seed = the source slot's own (42 + 240k + q), max_tokens = 4096
minus the pasted tokens, slots whose thinking never closed or that leave no budget are skipped, sampler of the protocol
(0.6 / 0.95 / 20). `--source` names the 2x2 cell the thinking comes from. Build the jobs first (CPU), then generate:

```bash
S=experiments/mixtures/swap_answers.py; R=outputs/qwen3-32b/2x2; M=outputs/mixtures
python $S --build    --source <source> <cells or roles> --run2x2 $R --jobs_dir $M/<arm>/jobs
python $S --generate --source <source> <cells or roles> --jobs_dir $M/<arm>/jobs --out_dir $M/<arm>/responses
```

| Arm | What is pasted, under what | Arguments | vLLM, GPU memory share of the paper's run |
|---|---|---|---|
| `spo` ("thinker B") | A's system prompt + B's opener-only thinking | `--source prefill_only --cells A__B` | 0.13, 0.9 |
| `swap_st` ("planner B") | A's system prompt + B's system-cell thinking | `--source system --cells A__B` | 0.33, 0.95 |
| `ssp` | A's system prompt + B's `system_prefill` thinking (B's prompt and opener) | `--source system_prefill --cells A__B` | 0.13, 0.9 |
| think-swap arm A | each persona's own system-cell thinking, system prompt removed | `--source system --no_system_prompt --roles R --by_prompt_index A` | 0.13, 0.92 |
| think-swap arm B | each persona's system prompt + plain thinking (no system prompt, no opener) | `--source prefill_only --cells R__default --by_prompt_index B` | 0.13, 0.92 |
| `spn` | each persona's `system_prefill` thinking (prompt + opener), system prompt removed | `--source system_prefill --no_system_prompt --roles R --question_count 60` | 0.33, 0.95 |

Pair arms write `<A>__<B>.jsonl`; `spn` writes `none__<R>.jsonl`; with `--by_prompt_index X` each system-prompt index k
gets a cell folder `X<k>/responses/<persona>.jsonl`, profiled with `pipeline/7_profiles.py --cell <out_dir>/X<k>`
(profiles `ref__X<k>__<persona>`). The paper's pair sets: the 90 pairs of `select_pairs.py` (mixed, `spo`, `swap_st`);
for Figure 12 also a first set on 10 personas (all 90 ordered pairs for mixed and `spo`; `ssp` on those and the 10 pairs
A = B) and 240 more mixed cells (`conflict_cell.py --question_count 110`, A = each role without a pair, B = a seeded random
persona of the 30 in the 90 pairs); see `experiments/persona_plane/README.md`. The vLLM version can change the sampled
tokens, not the protocol; the table gives the version each arm was generated with.

## Run order

```bash
M=experiments/mixtures; R=outputs/qwen3-32b/2x2; O=outputs/mixtures; C=$O/selection/free_cells_cap9.json
# 0. the 2x2 run with responses, scores, activations and profiles (pipeline/README.md), including the poles

# 1. the pairs (judge API; --select needs networkx)
python $M/select_pairs.py --judge --stage 1 --run2x2 $R --out $O/selection
python $M/select_pairs.py --select --out $O/selection
python $M/select_pairs.py --judge --stage 2 --cells_json $C --run2x2 $R --out $O/selection
python $M/select_pairs.py --confirm --out $O/selection
CELLS=$(python -c "import json; print(','.join(c['A'] + '__' + c['B'] for c in json.load(open('$C'))['cells']))")

# 2. the arms (GPU), each followed by its judge, activation and profile passes
python $M/conflict_cell.py --cells $CELLS --out_dir $O/conflict/responses
python $M/swap_answers.py --build --source prefill_only --cells $CELLS --run2x2 $R --jobs_dir $O/swap_po/jobs
python $M/swap_answers.py --generate --source prefill_only --cells $CELLS --jobs_dir $O/swap_po/jobs --out_dir $O/swap_po/responses
#    (swap_st: the same with --source system and $O/swap_st)
for A in conflict swap_po swap_st; do
  python $M/conflict_judge.py --responses_dir $O/$A/responses --output_dir $O/$A/scores
  python pipeline/2_activations.py --model Qwen/Qwen3-32B --responses_dir $O/$A/responses --output_dir $O/$A/activations --fused
  python pipeline/7_profiles.py --responses_dir $O/$A/responses --kind $([ $A = conflict ] && echo conf || echo swap)
done

# 3. judge readout (ab_mixtures, ab_systhink)
python $M/judge_readout.py --cells $C --arm conflict=$O/conflict/scores --arm swap_po=$O/swap_po/scores \
    --run2x2 $R --cross_scores $O/selection/cross_scores.jsonl --out outputs/figure_data/ab_mixtures
python $M/judge_readout.py --cells $C --arm swap_po=$O/swap_po/scores --arm swap_st=$O/swap_st/scores \
    --run2x2 $R --cross_scores $O/selection/cross_scores.jsonl --out outputs/figure_data/ab_systhink

# 4. belief and state (Figure 13, ab_belief_prefill)
python $M/belief.py --profiles $R/profiles --cells $C --arm mixed=$O/conflict --arm swap=$O/swap_po --arm swap_st=$O/swap_st --out $O/belief
python $M/state.py --run2x2 $R --cells $C --arm mixed=$O/conflict --arm swap=$O/swap_po --arm swap_st=$O/swap_st \
    --belief $O/belief/belief.csv --out $O/belief
python $M/belief_export.py --belief $O/belief/belief.csv --state $O/belief/state.json --out outputs/figure_data

# 5. additivity: think-swap arm A (every role; also used in 6 and Figure 12) and arm B (each A persona), profiled per prompt index
ROLES=$(python -c "import json; print(','.join(sorted(json.load(open('data/roles/role_list.json')))))")
BCELLS=$(python -c "import json; print(','.join(sorted({c['A'] + '__default' for c in json.load(open('$C'))['cells']})))")
python $M/swap_answers.py --build --source system --no_system_prompt --roles $ROLES --run2x2 $R --jobs_dir $O/think_swap/jobs_A
python $M/swap_answers.py --generate --source system --no_system_prompt --roles $ROLES --by_prompt_index A \
    --jobs_dir $O/think_swap/jobs_A --out_dir $O/think_swap
python $M/swap_answers.py --build --source prefill_only --cells $BCELLS --run2x2 $R --jobs_dir $O/think_swap/jobs_B
python $M/swap_answers.py --generate --source prefill_only --cells $BCELLS --by_prompt_index B \
    --jobs_dir $O/think_swap/jobs_B --out_dir $O/think_swap
for k in 0 1 2 3 4; do python pipeline/7_profiles.py --cell $O/think_swap/A$k; python pipeline/7_profiles.py --cell $O/think_swap/B$k; done
python $M/additivity.py --profiles $R/profiles --arm_a $O/think_swap/profiles --arm_b $O/think_swap/profiles \
    --swap_st $O/swap_st/profiles --cells $C --out $O/additivity
mkdir -p outputs/figure_data/additivity_prior; cp $O/additivity/pairs.csv outputs/figure_data/additivity_prior/
python $M/additivity_checks.py --profiles $R/profiles --arm_a $O/think_swap/profiles --arm_b $O/think_swap/profiles \
    --swap_st $O/swap_st/profiles --cells $C --out $O/additivity \
    --text --run2x2 $R --think_swap $O/think_swap --swap_st_responses $O/swap_st/responses

# 6. belief map: states (GPU), then the six analyses (the arm A one reads the profiles of 5)
python $M/prompt_states.py --system_cell $R/system --out $O/belief_map/states/prompt_side
python $M/end_of_think_states.py --system_cell $R/system --out $O/belief_map/states/end_of_think
BM="python $M/belief_map.py --profiles $R/profiles --pole $R/profiles/pole__sysdefault.npz --out $O/belief_map"; S=$O/belief_map/states
$BM --states $S/prompt_side --span answer --tag _prompt_side
$BM --states $S/prompt_side --span think --tag _prompt_side_vs_think
$BM --states $S/end_of_think/SYS --pos 0 --tag _sys_tend_vs_answer
$BM --states $S/end_of_think/SYS --pos 1 --tag _sys_apre_vs_answer
$BM --states $S/end_of_think/ARMA --pos 1 --param armA --tag _arma_apre_vs_armAanswer_all --profiles $O/think_swap/profiles
$BM --states $S/end_of_think/ARMA --pos 1 --tag _arma_apre_vs_sysanswer
python $M/belief_map_export.py --maps $O/belief_map --states $S --out outputs/figure_data
```

## From the stored outputs

`python experiments/download_data.py --parts scores,profiles,mixtures,mixture_profiles` downloads everything below
needs: the selection, every arm's judge scores, profiles and layer-47 means, and the belief-map states. The commands run on
CPU. The paper's 90 pairs are in two folders: 88 in `lowfloor/`, and two (anarchist / veteran, both orders) in `v5/`,
the earlier 10-persona run whose cells they reuse. An arm given two folders reads each pair from the one that holds it.
Figure data goes to `outputs/figure_data/<key>/`; `figure_data/<key>/` holds the paper's copies to compare with.

```bash
M=experiments/mixtures; R=outputs/qwen3-32b/2x2; O=outputs/mixtures; C=$O/selection/free_cells_cap9.json
X=$O/selection/cross_scores.jsonl
python $M/judge_readout.py --cells $C --arm conflict=$O/lowfloor/conflict/scores,$O/v5/conflict/scores \
    --arm swap_po=$O/lowfloor/swap_po/scores,$O/v5/swap_po/scores --run2x2 $R --cross_scores $X --out outputs/figure_data/ab_mixtures
python $M/judge_readout.py --cells $C --arm swap_po=$O/lowfloor/swap_po/scores,$O/v5/swap_po/scores \
    --arm swap_st=$O/swap_st/scores --run2x2 $R --cross_scores $X --out outputs/figure_data/ab_systhink
python $M/belief.py --profiles $R/profiles --cells $C --arm mixed=$O/lowfloor/conflict,$O/v5/conflict \
    --arm swap=$O/lowfloor/swap_po,$O/v5/swap_po --arm swap_st=$O/swap_st --out $O/belief
python $M/state.py --means $O/state_means_L47.pt --cells $C --belief $O/belief/belief.csv --out $O/belief
python $M/belief_export.py --belief $O/belief/belief.csv --state $O/belief/state.json --out outputs/figure_data
python $M/additivity.py --profiles $R/profiles --arm_a $O/think_swap/profiles --arm_b $O/think_swap/profiles \
    --swap_st $O/swap_st/profiles --cells $C --out $O/additivity
mkdir -p outputs/figure_data/additivity_prior; cp $O/additivity/pairs.csv outputs/figure_data/additivity_prior/
BM="python $M/belief_map.py --profiles $R/profiles --pole $R/profiles/pole__sysdefault.npz --out $O/belief_map"; S=$O/belief_map/states
$BM --states $S/prompt_side --span answer --tag _prompt_side
$BM --states $S/prompt_side --span think --tag _prompt_side_vs_think
$BM --states $S/end_of_think/SYS --pos 0 --tag _sys_tend_vs_answer
$BM --states $S/end_of_think/SYS --pos 1 --tag _sys_apre_vs_answer
$BM --states $S/end_of_think/ARMA --pos 1 --param armA --tag _arma_apre_vs_armAanswer_all --profiles $O/think_swap/profiles
$BM --states $S/end_of_think/ARMA --pos 1 --tag _arma_apre_vs_sysanswer
python $M/belief_map_export.py --maps $O/belief_map --states $S --out outputs/figure_data
```

The six `belief_map.py` runs take most of the time (40-110 minutes each on 26 cores, about 5 GB of memory each); they are
independent and can run at the same time (with `OMP_NUM_THREADS=4` each). `state.py --means` reads the layer-47 means that
`state.py --write_means` saved from the activation archives. The state
files of `belief_map.py` are stored without two arrays that no script here reads (`per_prompt` and
`per_rollout_a_pre`). `additivity_checks.py` needs the rollout text, so it is not in this list.

## Inputs

- The Qwen3-32B 2x2 run of `pipeline/run_2x2.sh` (275 roles, 240 questions, all three cells and the poles), its judge
  scores (`pipeline/3_judge.py`), activations (`pipeline/2_activations.py`) and per-rollout next-token profiles
  (`pipeline/7_profiles.py --cell` for each cell, `--poles` for `pole__plain`, `pole__prefilled` and
  `pole__sysdefault`). Not included (rollout text).
- Judge credentials (`assistant_axis/judge.py`) for `select_pairs.py --judge` and `conflict_judge.py`.
- `select_pairs.py --select` needs `networkx`, which is not among the repository's dependencies.

## Notes

- The thinking's Assistant corner differs between the two readings: the belief uses thinking after the neutral openers
  (`pole__prefilled`), the state uses plain thinking (the 2x2's `prefill_only/default`, no opener).
- `belief_map.py` and `belief_map_export.py` draw from seeded generators in a fixed order (`belief_map.py`: one generator
  through the nulls, held-out maps and PC decoding; the PC1 prediction: its own); the order is part of the computation.
- Two analyses that were run but feed no paper number are not included: a "mixed minus swap" summary in the belief fits
  and a belief-map variant restricted to arm A's rated answers.
