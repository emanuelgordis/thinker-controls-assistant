# order_act_logprob (Figure 9)

`ordering.json`
- `pc_rho_act_vs_logprob`: the Spearman correlation, for PC1-10, between the 275 personas' loadings on activation PC k and on
  log-probability PC k (the figure shows |rho|).
- `assistant_axis_rho`, `assistant_axis_rho_ci95`, `n_personas`: the same correlation for the Assistant axis built each way, with
  a bootstrap 95% CI over personas.
- `variance_share.activations`, `variance_share.logprob`: each PC's share of the variance in its space.
- `null_95_familywise`: the threshold below which numbers are printed grey. It is the 95th percentile of the largest |rho| in a
  PC x PC grid under a persona-label permutation, taking the maximum over the four banks.

How the numbers were computed (Qwen3-32B, the 2x2's system-prompt cell: 275 personas x 1,200 rollouts, answers only):
- Activation bank: each persona's mean layer-32 residual stream over its answer tokens, for answers the frozen judge rated fully
  in role. PCA is run after centring on the persona mean.
- Log-probability bank: the log of each persona's mean next-token distribution over the same rated answers (floor 1e-9). PCA
  weights tokens by m = (persona centroid + the default-system-prompt answers' distribution) / 2.
- In both banks each PC is signed toward that bank's default Assistant, and a persona's loading on a PC is the cosine with the
  centred persona vector (weighted cosine in log space).
- Assistant axis:
  - Activations: the default minus the persona mean.
  - Log-probability: log(default-system-prompt answers) minus the persona mean of log profiles.
  - Each persona's coordinate is its projection on the axis; the figure's rho compares the two persona orders.

Scripts (this repo):
- pipeline/2_activations.py, pipeline/3_judge.py, pipeline/4_vectors.py, pipeline/5_axis.py (activation vectors and axis)
- pipeline/7_profiles.py (profiles)
- experiments/persona_plane/logprob_axis.py (log-probability axis; with --run, the activation-axis coordinates)
- experiments/persona_plane/ordering.py (PCs, loadings, rho, null, assistant-axis rho and CI; this file)
  (the threshold also needs Lu et al.'s released Qwen3-32B role vectors: Hugging Face dataset lu-christina/assistant-axis-vectors)
- figures/order_act_logprob.py (figure)
