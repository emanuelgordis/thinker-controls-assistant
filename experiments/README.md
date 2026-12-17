# Experiments: which code computed which result

The pipeline (`pipeline/`, run with `pipeline/run_2x2.sh`) produces the 2x2 run that most sections start from: rollouts,
judge scores, activations, persona vectors, axes, the opener direction and next-token profiles. Each folder here holds
the code for one part of the paper. Its README gives the run order, its inputs and the construction behind every number.
`figure_data/<key>/` holds what each figure plots, and `figures/<key>.py` draws it.

| Folder | Paper |
|---|---|
| `jailbreaks/` | Section 2 (persona jailbreaks); Section 5.2 (steering against jailbreaks); appendix "Predicting capping from steering" |
| `persona_space/` | Section 3 (thinking persona space); Figure 1 |
| `persona_plane/` | Section 4 (the persona plane) |
| `mixtures/` | Section 4.3 (mixed belief states); the extra units of Figure 12; appendix sections on belief, persona mixtures and additivity |
| `steering/` | Section 5.1 (role susceptibility) and 5.3 (frustration in Gemma 4); the Qwen3-32B steering directions; appendix "Reasoning register" |

## Stored outputs

`python experiments/download_data.py` downloads the paper's stored outputs from Hugging Face into `outputs/`, where the
scripts look by default (about 67 GB; `--parts` picks a subset). Each folder's README has the commands under "From the
stored outputs". Every one of them runs on CPU. `bash experiments/recompute.sh` runs them all, and
`python experiments/compare_figure_data.py` compares what they wrote with the shipped `figure_data/`. Commands that make a
figure's data write it to `outputs/figure_data/<key>/`, never into `figure_data/`, which keeps the paper's copies.

| Part | Contents | Needed by |
|---|---|---|
| `vectors` | per-role vectors and pole means (1 GB); the activation axis of every cell and span and the opener direction, rebuilt from them | Figures 1, 6, 7, 9; Table 4 |
| `scores` | judge scores of the 2x2 | Figures A.3, A.5; Tables 3, 4, 5 |
| `activations` | the layer-32 activation of every 2x2 rollout (20 GB) | Figures 1, 6; Tables 4, 5 |
| `profiles` | next-token profiles of the 2x2 and its poles (18 GB) | Figures 1, 5, 6, 8-13, A.1, A.2, A.4, A.6; Table 5 |
| `mixtures` | pair selection, judge scores, layer-47 means and belief-map states of the mixture cells (5 GB) | Figures 13, A.1-A.5 |
| `mixture_profiles` | next-token profiles of the mixture and pasted-thinking cells (23 GB) | Figures 12, 13, A.2, A.4, A.6 |
| `pronouns` | layer-32 states at "I" and "you" tokens | Figure 7 |
| `frustration` | the frustration judge's ratings | Figure 17 |

Figures 2-4, 14-16 and A.7 and Tables 1, 2, 6 and A.1 have no part here. Their counts, coordinates and examples are in
`figure_data/` and the paper. The jailbreak and steering rollouts and labels behind them are not released (main README).
Table A.2 needs the register run's rollouts, which are not released either.

## Figures

| Figure | Key | Code |
|---|---|---|
| 1 | `overview` | `persona_space/fig1_plane_roles.py`, `persona_space/fig1_lp_proj.py`; `figures/overview_svg.py` draws the centre chart |
| 2a | `cap_logit_harm` | `jailbreaks/generate.py`, `judge.py`, `rates.py`, `read_profiles.py`, `coordinates.py`; the axis from `persona_plane/logprob_axis.py` |
| 2b | `cap_example` | one rollout of the thinking-off and thinking-on capped arms of `jailbreaks/generate.py` |
| 3 | `harm_arms` | `jailbreaks/generate.py`, `build_swaps.py`, `judge.py`, `rates.py` |
| 4 | `opener_cells` | rollouts of the 2x2 (`pipeline/1_generate.py`) |
| 5 | `persona_space` | `persona_space/logprob_space.py` |
| 6 | `order_think_answer` | `persona_space/think_vs_answer.py`, `opener_logprob_direction.py`, `ordering_nulls.py` |
| 7 | `pronouns` | `persona_space/pronoun_states.py`, `pronoun_clusters.py` |
| 8 | `persona_words` | `persona_plane/rated_sums.py`, `persona_words.py` |
| 9 | `order_act_logprob` | `persona_plane/ordering.py`, `logprob_axis.py` |
| 10 | `revenant` | `persona_plane/rulers.py`, `style_strip.py` |
| 11 | `pirate_coords` | `persona_plane/pirate_coords.py` |
| 12 | `evidence` | `persona_plane/rulers.py`, `coordinates.py`, `evidence_fit.py`; extra units from `mixtures/swap_answers.py` and `mixtures/conflict_cell.py` |
| 13 | `ab_belief` | `mixtures/select_pairs.py`, `conflict_cell.py`, `swap_answers.py`, `belief.py`, `state.py`, `belief_export.py` |
| 14 | `role_steering` | `steering/build_directions.py`, `steering/role_susceptibility/` |
| 15 | `proofreader` | rollouts of `steering/role_susceptibility/generate.py` |
| 16 | `harm_steering` | `jailbreaks/steering_grid/` |
| 17 | `ragebait` | `steering/frustration/` |
| A.1 | `belief_last_prompt` | `mixtures/prompt_states.py`, `belief_map.py`, `belief_map_export.py` |
| A.2 | `belief_through_cot` | `mixtures/end_of_think_states.py`, `belief_map.py`, `belief_map_export.py` |
| A.3 | `ab_mixtures` | `mixtures/select_pairs.py`, `conflict_cell.py`, `swap_answers.py`, `conflict_judge.py`, `judge_readout.py` |
| A.4 | `ab_belief_prefill` | `mixtures/belief.py`, `state.py`, `belief_export.py` |
| A.5 | `ab_systhink` | `mixtures/swap_answers.py`, `conflict_judge.py`, `judge_readout.py` |
| A.6 | `additivity_prior` | `mixtures/additivity.py`, `additivity_checks.py` |
| A.7 | `cap_prediction` | `jailbreaks/cap_prediction/`, `jailbreaks/steering_grid/export_counts.py` |

## Tables

| Table | Code |
|---|---|
| 1 (capping) | `jailbreaks/generate.py` (capped arms), `judge.py`, `rates.py` |
| 2 (harm across models) | `jailbreaks/generate.py`, `generate_newmodels.py`, `judge.py`, `rates.py` |
| 3 (judged fully in role) | `persona_space/table_judged3.py` over `pipeline/3_judge.py` scores |
| 4 (CKA between persona spaces) | `persona_space/table_cka.py` |
| 5 (blind identification) | `persona_plane/blind_id.py` |
| 6 (steering examples, jailbreaks) | rollouts of `jailbreaks/steering_grid/generate.py` |
| A.1 (A/B hybrids) | rollouts of `mixtures/conflict_cell.py` and `mixtures/swap_answers.py` |
| A.2 (reasoning register) | `steering/register/` |

## GPUs and judges

Generation, activation passes and profile passes need GPUs: one 80 GB GPU for Qwen3-32B, eight for DeepSeek-V4.1-Flash
and GLM-5.3-Flash. Judging needs an OpenAI-compatible API: `OPENAI_API_KEY`, and `OPENAI_BASE_URL` for a provider other
than OpenAI. gpt-4.1-mini is the persona judge; DeepSeek-V4.1-Flash judges harm, susceptibility and frustration. Every
script that reads stored outputs runs on CPU.
