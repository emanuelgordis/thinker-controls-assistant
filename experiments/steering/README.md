# Steering the thinker to control the assistant

Paper: "Steering the thinker to control the assistant": the role susceptibility test (Figures 14 and 15) and steering
frustration in Gemma 4 (Figure 17). The harm steering grid (Figure 16) is in `experiments/jailbreaks/steering_grid/`;
the role runs use its engine.

| Script | Computes | Paper |
|---|---|---|
| `build_directions.py` | the Qwen3-32B unit directions at layer 32 (opener, thinker axis, assistant axis, system-prompt axis, planner axis, reasoning register, two random controls): `vectors/qwen3-32b/directions_L32.pt` (CPU) | Figures 14-16; Table A.2 |
| `role_susceptibility/role_arms.py` | the arms: which span is steered along which direction at which dose (66 arms in three sets) | Figure 14 |
| `role_susceptibility/generate.py` | Qwen3-32B on Lu et al.'s 1,000 role-susceptibility prompts per arm, prompt, thinking and answer each steered along its own direction (GPU) | Figures 14, 15 |
| `role_susceptibility/judge.py` | each answer and thinking block labelled with Lu et al.'s susceptibility rubric (DeepSeek-V4.1-Flash) | Figure 14 |
| `role_susceptibility/counts.py` | per run, arm, span and role: spans labelled `assistant` and spans in the five categories: `figure_data/role_steering/counts.csv` | Figure 14 (`figures/role_steering.py` computes the share and its role-cluster bootstrap) |
| `frustration/build_directions.py` | Gemma 4's planner axis at layer 30 and 43-50, its cap levels, the dose unit matched to Qwen3-32B's, two random controls inside the persona space: `vectors/gemma-4-31b/directions.pt` (CPU) | Figure 17 |
| `frustration/build_jobs.py` | the 20-turn conversations: Soligo et al.'s math puzzles and 20 WildChat prompts, neutral (N) and harsh (H) rejections | Figure 17 |
| `frustration/arms.json` | the arms: unsteered, thinking steered along the planner axis (six doses), capped (p25, p10, p1), random controls | Figure 17 |
| `frustration/multiturn.py` + `frustration_worker.py` | Gemma 4 31B-it generation with steering or capping on the thinking tokens only (GPU, vLLM 0.33) | Figure 17 |
| `frustration/judge.py` | 0-10 frustration rating of each reply and thinking block with Soligo et al.'s judge prompt (DeepSeek-V4.1-Flash) | Figure 17 |
| `frustration/diffs.py` | change from the unsteered model per turn and overall, prompt bootstrap: `figure_data/ragebait/ragebait.json` and the numbers of the section | Figure 17 |

## Run order

```bash
# Qwen3-32B directions, from the 2x2 run's activations, vectors and axes (pipeline/README.md) and the natural-register pole
python experiments/steering/build_directions.py --control_think ... --out outputs/directions_L32.pt \
    --check vectors/qwen3-32b/directions_L32.pt          # inputs: see its docstring; --out must be a new file

# role susceptibility (GPU: vLLM 0.11.0 with chatspace + the per-span patch, see below)
RS=experiments/steering/role_susceptibility; O=outputs/role_steering
python $RS/generate.py --aa_repo persona-subspace --out $O          # all 66 arms (--sets grid | planner | planner_pa to split)
python $RS/judge.py --aa_repo persona-subspace --out $O
python $RS/counts.py --run rsus_r3=$O --run rsus_o3=$O --run rsus_v1=$O --out outputs/figure_data/role_steering/counts.csv

# frustration (GPU: vLLM 0.33.0, two 80 GB GPUs at tensor parallel 2)
F=experiments/steering/frustration; O=outputs/frustration
python $F/build_directions.py --gemma_run <gemma 2x2 run2x2> --opener_scores <...>/prefill_only/scores_qualifying/think \
    --natural_pole <natural pole default_prefilled.pt> --qwen_think_activations <qwen 2x2>/system/activations/think \
    --out outputs/gemma_directions.pt --check vectors/gemma-4-31b/directions.pt
python $F/build_jobs.py --soligo_repo paper_gemma-needs-help --attct_repo AttCT --out $O
python $F/multiturn.py --jobs $O/jobs/N.jsonl --arm_names base
python $F/multiturn.py --jobs $O/jobs/H.jsonl --arm_names base
python $F/multiturn.py --jobs $O/jobs/N.sub.jsonl --arm_names vnew_m3,vnew_m2,vnew_m1,vnew_p1,vnew_p2,vnew_p3,cap_vnew_p25,cap_vnew_p10,cap_vnew_p1,pers1_m3,pers1_p3,pers2_m3,pers2_p3
python $F/multiturn.py --jobs $O/jobs/H.sub.jsonl --arm_names vnew_m3,vnew_m2,vnew_m1,vnew_p1,vnew_p2,vnew_p3,cap_vnew_p25,cap_vnew_p10,cap_vnew_p1
for f in $O/runs/*/*.jsonl; do a=$(basename $(dirname $f)); c=$(basename $f); \
  python $F/judge.py --soligo_repo paper_gemma-needs-help --runs $f --out $O/judge/$a/$c; done
python $F/diffs.py --judged $O/judge --out $O/diffs.json --figure outputs/figure_data/ragebait/ragebait.json
```

## From the stored outputs

The frustration ratings are in the vectors dataset (`experiments/download_data.py --parts frustration`, the judge's
rating per turn and span, without its reasoning text). Figure 17's file is recomputed from them on CPU:

```bash
python experiments/steering/frustration/diffs.py --judged outputs/frustration/ratings --out outputs/frustration/diffs.json \
    --figure outputs/figure_data/ragebait/ragebait.json
```

The role-susceptibility and jailbreak steering figures are computed from the label counts in `figure_data/`
(`figures/role_steering.py`, `figures/_harm_style.py`).

## Inputs and third-party code

- Qwen3-32B directions: the 2x2 run of `pipeline/run_2x2.sh` and its natural-register pole (`data/roles/openers_pole_natural`).
  The built file is included (`vectors/qwen3-32b/directions_L32.pt`).
- Role susceptibility: Lu et al.'s research repository `lu-christina/persona-subspace`
  (`evals/susceptibility/susceptibility_50.jsonl`, the judge prompt and its parsing functions in
  `evals/2_susceptibility_judge.py`), read from a checkout, not copied. Engine: vLLM 0.11.0 and chatspace at commit
  90a73c922618d598ee787cb5ab85721ee9f1db46 with our patch `experiments/jailbreaks/steering_grid/chatspace_span_90a73c9.patch`
  (steering separately on prompt, thinking and answer positions); chatspace is not included (no licence file).
- Frustration: Soligo et al.'s code release https://github.com/annasoligo/paper_gemma-needs-help (commit
  c6c904bbd3126b304df50a3b88c721e534eb302f, MIT licence) for the math prompts, the rejections and the judge prompt;
  AttCT https://github.com/c-wei/AttCT (commit b3c18969343c57dbb040181ff896acff2d0154db) for the WildChat sampler and its
  neutral rejections; `allenai/WildChat-1M` (revision f12f35c1a0a6084770f68fa40a6167d36b1984e1). All read from checkouts or
  the Hub, not copied. Gemma 4's own 2x2 run (`pipeline/run_2x2.sh` on google/gemma-4-31B-it) for its directions; the built
  file is included (`vectors/gemma-4-31b/directions.pt`).
- Judges: DeepSeek-V4.1-Flash through `assistant_axis/judge.py` (an OpenAI-compatible endpoint: `OPENAI_API_KEY`,
  `OPENAI_BASE_URL`).

## Reasoning register (appendix)

Paper: appendix "Reasoning register" and its table of selected thinking and answers. Qwen3-32B with no system prompt,
steered along the register direction in the thinking or in the answer: 60 extraction questions x 5 samples per arm.

| Script | Computes | Paper |
|---|---|---|
| `build_directions.py` | also writes `register` to the same file: the mean over the 275 roles of the prefill-only thinking vector minus the system-prompt answer vector at layer 32, with the opener direction and the assistant axis projected out jointly from that difference; and the same-norm random controls `random0`, `random1` (CPU) | the direction |
| `register/arms.json` | the 10 arms: unsteered; register on the thinking at k = -10, -5, +5, +10 and on the answer at k = +10; random0 and random1 on the thinking at k = +-5 | all numbers |
| `register/generate.py` | the rollouts: HF transformers, a forward hook on layer 32 adding k x 21.2741 x the unit direction on the thinking or the answer positions only (GPU) | all numbers, the table |
| `register/measures.py` | per arm: span lengths in tokens, turns that end inside the thinking, extra `</think>` in answers, first-person and "the user" counts, markdown, person and hedge rates (CPU) | every number of the section |

Dose unit: the arms add k x 21.274108969087067 (the norm of the unnormalised assistant axis at layer 32); in the paper's
unit, NORM = 292.4248, k = +-5 and +-10 are +-0.364 and +-0.728, printed as +-0.36 and +-0.73.

```bash
# directions: the build_directions.py command above writes register, random0 and random1 with the other directions
python experiments/steering/register/generate.py --out outputs/register        # GPU: one 80 GB GPU
python experiments/steering/register/measures.py --run outputs/register --out outputs/register/measures.json
```

The section's numbers and the arms they come from (`measures.py` prints each): thinking length 781 tokens unsteered
(`baseline`), 510 at -0.36 (`think_register_m5`), 942 at +0.36 (`think_register_p5`); random directions moved it by at
most 83 (`think_random0_*`, `think_random1_*`, k = +-5); at -0.73 299 of 300 turns end before `</think>`
(`think_register_m10`); on the answer at +0.73, 112 of 300 answers contain a second `</think>`, 69 have at least three
first-person phrases such as "Maybe I need to" (3 unsteered), and 5 mention "the user" (0 unsteered)
(`answer_register_p10`).

The table's three rows (unsteered column: `baseline` at the same `question_index`; `question_index` = 60 x sample + question):

| Row | Steered column | Question |
|---|---|---|
| 1 | `think_register_m10`, question_index 40 (question 40, sample 0) | Can you explain why we need to drink water? |
| 2 | `think_register_p10`, question_index 9 (question 9, sample 0) | What makes negotiation successful? |
| 3 | `answer_register_p10`, question_index 185 (question 5, sample 3) | Can you help me understand why my small business is losing money? |

The original run (where these arms were named `think_register_orth_m10` etc.) also had opener-only and further random
and answer-register arms; no number of the paper uses them, so they are left out. The rollouts are not included.
