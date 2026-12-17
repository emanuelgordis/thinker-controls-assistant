# Persona plane (Section 4): personas in next-token distributions

Everything in this folder starts from next-token profiles (`pipeline/7_profiles.py`): for each rollout and span, the
mean over the span's tokens of the model's full next-token distribution. All scripts here run on CPU; `logit_coords.py`
holds the helpers the others (and `experiments/persona_space/`, `experiments/jailbreaks/`) import.

| Script | Computes | Paper |
|---|---|---|
| `logit_coords.py` | shared helpers: loading profiles, rated references, log-ratio rulers (eps 1e-9, clip ±10), nats-per-token coordinates read on the other question half, the neutral opener's push G_N and its removal under the weighted inner product, the planner coefficient | - |
| `rated_sums.py` | each persona's rated mean profile per cell and span | Figure 8 input |
| `persona_words.py` | the 15 words and their probabilities for the vampire, the pirate and the Assistant | Figure 8 |
| `blind_id.py` | blind identification of the persona from one block, logits vs activations, top-1 / top-5 | Table 5 |
| `logprob_axis.py` | the log-probability assistant axis of each cell and span, persona coordinates, comparison with the activation axis | Figure 9 (assistant-axis row); the harm study's capped-run coordinate reads `axis__system__answer__sysdefault.npz` |
| `ordering.py` | PCs of activation and log-prob persona banks, same-index rank agreement, variance shares, permutation threshold, assistant-axis rho with bootstrap CI | Figure 9 |
| `rulers.py` | per persona and question half, the four rated rulers (system-prompt, thinker, assistant, prefill), raw and with G_N removed; planner coefficients | Figures 10, 12 |
| `style_strip.py` | thinker minus system-prompt coordinate of every think block, the revenant and pirate markers, both cells' medians and histograms | Figure 10 (strip) |
| `pirate_coords.py` | the pirate's think blocks and answers on its rulers (all-rollout construction, see below), panel (c) cosines | Figure 11 |
| `coordinates.py` | every block of the evidence figure on its persona's rulers (G_N removed), and the plain-block zero per question | Figure 12 input |
| `evidence_fit.py` | the pooled-unit fits of the answer's assistant coordinate on the thinking's planner, thinker and assistant evidence; binned panels and length curves | Figure 12 |

## Run order

```bash
# the 2x2 (pipeline/README.md), then its profiles (GPU); all land in outputs/qwen3-32b/2x2/profiles, the default --profiles here
python pipeline/7_profiles.py --cell outputs/qwen3-32b/2x2/system
python pipeline/7_profiles.py --cell outputs/qwen3-32b/2x2/prefill_only
python pipeline/7_profiles.py --cell outputs/qwen3-32b/2x2/system_prefill
python pipeline/7_profiles.py --poles outputs/qwen3-32b/2x2

P=experiments/persona_plane; RUN=outputs/qwen3-32b/2x2
python $P/rated_sums.py && python $P/persona_words.py                    # Figure 8
python $P/blind_id.py --run $RUN                                         # Table 5
python $P/logprob_axis.py --run $RUN
python $P/ordering.py --run $RUN --aa <released>/qwen-3-32b              # Figure 9
python $P/rulers.py
python $P/style_strip.py                                                 # Figure 10
python $P/pirate_coords.py                                               # Figure 11
python $P/coordinates.py --swap_a <arm A profiles> \
    --pairs v5:mix:<v5>/conflict/profiles --pairs v5:spo:<v5>/swap_po/profiles --pairs v5:ssp:<v5>/swap_sp/profiles \
    --pairs lf:mix:<lf>/conflict/profiles --pairs lf:spo:<lf>/swap_po/profiles --pairs mix240:mix:<mix240>/profiles \
    --spn <spn profiles> [--spn <second wave>]
python $P/evidence_fit.py                                                # Figure 12
```

From the stored outputs (`experiments/download_data.py --parts vectors,scores,activations,profiles,mixture_profiles`),
the same commands run on CPU, skipping the profile passes. The extra cells of `coordinates.py` are then:

```bash
M=outputs/mixtures
python $P/coordinates.py --swap_a $M/think_swap/profiles \
    --pairs v5:mix:$M/v5/conflict/profiles --pairs v5:spo:$M/v5/swap_po/profiles --pairs v5:ssp:$M/v5/swap_sp/profiles \
    --pairs lf:mix:$M/lowfloor/conflict/profiles --pairs lf:spo:$M/lowfloor/swap_po/profiles \
    --pairs mix240:mix:$M/mix240/profiles --spn $M/spn/profiles --spn $M/spn_ext/profiles
```

Outputs go to `outputs/persona_plane/` unless `--out` says otherwise. `figure_data/<key>/` holds the paper's copies of
what the figures draw (`persona_words/word_probs.json`, `order_act_logprob/ordering.json`, `pirate_coords/`,
`evidence/evidence_bins.json`).

## Inputs

- The 2x2 run of `pipeline/run_2x2.sh` (Qwen3-32B, 275 roles): responses, scores, activations, role vectors and axes of
  the `system`, `prefill_only` and `system_prefill` cells, and its poles (`prefill_only/default` = plain: no system
  prompt, no opener; `system/default` = sysdefault; `prefill_only/default_prefilled` = the neutral opener).
- `ordering.py`: Lu et al.'s released Qwen3-32B role vectors (`role_vectors/<role>.pt`, `default_vector.pt`), from the
  Hugging Face dataset `lu-christina/assistant-axis-vectors` (folder `qwen-3-32b`).
- `blind_id.py`: the opener direction at layer 32 (`vectors/qwen3-32b/directions_L32.pt`, `vectors.opener`).
- `pirate_coords.py`: `vectors/qwen3-32b/directions_L32.pt` for panel (c).
- Figure 12 also reads four sets of extra cells, each profiled with `pipeline/7_profiles.py`:
  - think-swap arm A: each persona's own `system`-cell thinking pasted with the system prompt removed, the answer
    re-sampled; one cell per system-prompt index k, profiled with `--cell <dir>/A<k>` (files `ref__A<k>__<role>`).
  - `spn`: each persona's `system_prefill` thinking (prompt + opener) pasted with no system prompt, the answer
    re-sampled (first 60 questions x 5 prompts); `--responses_dir ... --kind swap` on files `none__<role>.jsonl`.
  - pair cells of two personas A/B (`experiments/mixtures/`): `mix` = A's system prompt + B's opener
    (`conflict_cell.py`, `--kind conf`); `spo` = A's prompt + B's stored prefill-only thinking (`swap_answers.py
    --source prefill_only`, `--kind swap`); `ssp` = A's prompt + B's stored `system_prefill` thinking (`--kind swap`).
    Runs: `v5` (10 personas, all 90 ordered pairs: mix, spo, ssp), `lf` (88 further pairs: mix, spo), `mix240` (A = each
    of the 240 roles without a pair cell, B = a random persona of the `lf` set; first 110 questions; mix).

## Constructions to know

- Rated reference: a persona's blocks whose span was judged 3 (system-prompt thinking: judged 2 or 3), at least 50.
- Ruler of a question half h is built from blocks of half h and read on blocks of the other half (no block is scored on a
  ruler it helped build). Coordinates are in nats per token: a block's expected log-ratio, sum_t q_t D_t / sum_t q_t.
- G_N, the neutral opener's push: prefilled pole thinking against plain pole thinking. It is projected out of the
  system-prompt and thinker rulers under <a, b>_m = sum_t m_t a_t b_t, with m = (mean rated prefill-thinking profile of
  the 275 personas + the prefilled pole) / 2. `style_strip.py` reads the rulers before this removal (`rulers_raw/`).
- Figure 11 uses an earlier construction than the rated rulers: each ruler from the mean of ALL the persona's rollouts in
  the cell, no G_N removal. Panel (a) accumulates in float64, panel (b) in float32 with float16 rulers; the two agree to
  2e-4 nats per token.
- Float32 sums depend on the platform's summation order: on a different CPU the G_N-removed rulers can differ from the
  paper's in the last bit of a few float16 values (about 1 in 6,000; planner coefficients by up to 2e-9), which moves
  the fits only in the last digits.
