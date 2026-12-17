# Section 3: the thinking persona space

These scripts compute the numbers of Figures 1, 5, 6 and 7, the judged-3 table, and the CKA table. The pipeline
(`pipeline/`, run with `run_2x2.sh`) makes their inputs. Each script's docstring gives the construction in full.
Every script runs from the repo root, with defaults under `outputs/qwen3-32b/2x2/`, and writes to `outputs/persona_space/`.
The files in `figure_data/` are these outputs for the paper's run.

| Script | Computes | Paper |
|---|---|---|
| `table_judged3.py` | median over personas of the share of judged rollouts scored 3, per condition and span (prints) | Table "Share of rollouts the judge scored fully in role" |
| `logprob_space.py` | log-prob persona spaces: PC1-3 and the assistant axis of the answer and thinking spaces, with the one-arm opener push removed | Figure 5 (`figure_data/persona_space/persona_space_values.json`) |
| `opener_logprob_direction.py` | the two-arm opener direction in log-prob space | input of Figure 6, row 1 |
| `ordering_nulls.py` | permutation nulls for role-order agreement (against Lu et al.'s released role vectors) | Figure 6, the greying threshold |
| `think_vs_answer.py` | thinking vs answer PCs: log-prob role order (row 1), activation direction cosines (row 2), variance shares | Figure 6 (`figure_data/order_think_answer/strip_values.json`) |
| `table_cka.py` (+ `cka_reference.py`) | linear CKA between four activation persona banks, raw and with the opener direction removed (prints) | Table "Centered kernel alignment between persona spaces" |
| `pronoun_states.py` | layer-32 states at "I" / "you" tokens of default rollouts, and quote flags (GPU) | input of Figure 7 |
| `pronoun_clusters.py` | persona-cluster z-scores of those states, think vs answer, question bootstrap | Figure 7 (`figure_data/pronouns/pronoun_clusters2.json`) |
| `fig1_plane_roles.py` | activations: planner and thinker personas on the persona plane, thinking on the assistant PCs, the demon examples | Figure 1 (`figure_data/overview/fig1_plane_roles.json`) |
| `fig1_lp_proj.py` | log-prob: the assistant persona space (PC1-2) with the thinking projected onto it | Figure 1 (`figure_data/overview/fig1_lp_proj.json`) |

`figures/overview_svg.py` draws Figure 1's centre chart from the two `fig1_*` files.

## Run order

1. The 2x2 pipeline, `run_2x2.sh <out> all`. It writes role vectors, `system/axis_answer.pt`, the activation
   archives, the scores, and `opener_direction.pt` (step 6). It also generates the natural-register neutral-opener
   cell, `prefill_only_natural/`.
2. Next-token profiles, from `pipeline/7_profiles.py`:
   - `--cell` on `system` and `prefill_only`;
   - `--poles` (plain, prefilled, sysdefault);
   - `--responses_dir <out>/prefill_only_natural/responses --kind pole --roles default_prefilled` (the natural pole).
3. Then the scripts:
   - `table_judged3.py`, `table_cka.py`, `fig1_plane_roles.py` (activations, scores)
   - `logprob_space.py`, `fig1_lp_proj.py` (profiles)
   - `opener_logprob_direction.py`, then `ordering_nulls.py`, then `think_vs_answer.py` (Figure 6)
   - `pronoun_states.py` (GPU), then `pronoun_clusters.py` (Figure 7)

## From the stored outputs

After `python experiments/download_data.py --parts vectors,scores,activations,profiles,pronouns`, every script but
`pronoun_states.py` runs with its defaults (CPU). Each writes the file its row of the table names.

```bash
S=experiments/persona_space
python $S/table_judged3.py; python $S/table_cka.py; python $S/fig1_plane_roles.py
python $S/logprob_space.py; python $S/fig1_lp_proj.py
python $S/opener_logprob_direction.py
python $S/ordering_nulls.py --released <lu-christina/assistant-axis-vectors>/qwen-3-32b
python $S/think_vs_answer.py
python $S/pronoun_clusters.py
```

The download has layer 32 of every rollout instead of the full activation archives. `table_cka.py`,
`fig1_plane_roles.py` and `think_vs_answer.py` read that layer through `experiments/activation_rows.py`. The values are
the same as from the archives. `opener_direction.pt` is rebuilt from the pole means (`6_opener_direction.py --pole_means`).

## Inputs from outside this repo

- **Lu et al.'s released Qwen3-32B role vectors**, used only by `ordering_nulls.py`. They are the public
  Hugging Face dataset `lu-christina/assistant-axis-vectors` (folder `qwen-3-32b/`, `role_vectors/<role>.pt`):
  `huggingface_hub.snapshot_download("lu-christina/assistant-axis-vectors", repo_type="dataset", allow_patterns="qwen-3-32b/role_vectors/*")`.
- **Default rollouts for Figure 7.** `pronoun_states.py` reads a responses file of the default role with no system
  prompt and no opener, thinking on. The paper used 300 rollouts (the first 60 extraction questions x 5 samples). They
  came from the unsteered arm of a steering run that generated in two phases with transformers. The rollouts are not
  included; any default rollouts in the pipeline's schema can be used.
- `cka_reference.py` holds three functions copied verbatim from Kornblith et al.'s reference notebook
  (google-research/google-research, `representation_similarity/Demo.ipynb`, Apache-2.0; the notice is in the file).

## Shared code used here

- `experiments/persona_plane/logit_coords.py`: the profile files and the dense-sum loader (`ref_path`, `pole_path`,
  `load_sums`, `prof`, constants).
- `pipeline/6_opener_direction.py`: loading the opener direction and the mean of a think archive.

The persona spaces use a numpy SVD instead of `assistant_axis/pca.py`. Their constructions need the opener removed
before centring, signs fixed toward a pole, cosine loadings, and a weighted metric in log-prob space, and that
module's scikit-learn PCA provides none of these.
