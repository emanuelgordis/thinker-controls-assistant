# evidence (Figure 12)

`evidence_bins.json`
- `bins.a_pt[condition]`: panel (a), planner evidence (nats per token).
- `bins.i_pt[condition]`: panel (b), thinker evidence (nats per token).
- Fields of each bin:
  - `x`: bin centre.
  - `y`: median over roles of the fitted answer assistant coordinate at x.
  - `lo` / `hi`: 95% bootstrap band over roles.
  - `n_units` / `n_roles`: units and roles behind the bin.
- `length[condition]`: panel (c). `x_tokens` is the thinking-length sextile centre; `weight.med / lo / hi` is the total weight of
  a block's evidence at that length (the script divides by length for "weight per token"); `n_roles`.
- Conditions:
  - `A`: system-prompt thinking pasted with the prompt removed before the answer.
  - `S`: system-prompt thinking.
  - `O`: prefill (opener) only.
  - `SP`: system prompt + prefill.
- `min_units`: the minimum number of units a bin needs to be drawn.
- Bins centred below 0 are stored but not drawn (the evidence axes start at 0).

How the numbers were computed (Qwen3-32B; 275 personas):
- Coordinates:
  - Every block is scored on its persona's log-ratio rulers in nats per token. The rulers are built as for Figure 11, but from the
    rollouts rated fully in role.
  - The neutral opener's own push is projected out of the two thinking rulers.
  - Every coordinate is measured from the same question's plain blocks.
  - Planner evidence = system-prompt evidence - c x thinker evidence. c is the projection coefficient of the system-prompt ruler
    on the thinker ruler.
- Units: blocks of rollouts. Sources:
  - the 2x2 cells (S, O, SP);
  - the think-swap arm and a prompt-removed re-sampling of system_prefill thinking (A);
  - A/B mixture cells: A's system prompt with B's opener, counted as S for A and O for B. These include one new cell for every role
    that had none.
- Fit: per role and condition, the answer's assistant coordinate is regressed on the thinking's evidence (own and the other
  persona's rulers).
- Bins need at least 30 units of at least 5 rollouts each. Bands come from a bootstrap over roles.
- Line A here excludes the ten personas' old system-prompt swap cells.

Scripts (this repo):
- pipeline/7_profiles.py (profiles of the 2x2 cells, poles and extra cells)
- experiments/mixtures/conflict_cell.py, experiments/mixtures/swap_answers.py (generation of the mixture and swap cells)
- experiments/persona_plane/rulers.py (rated rulers, neutral-opener push removed, planner coefficients)
- experiments/persona_plane/coordinates.py (every block on its persona's rulers, plain zeros)
- experiments/persona_plane/evidence_fit.py (fits, bins, length curves; evidence_bins.json)
- figures/evidence.py (figure)
- Not in this repo: the generation of think-swap arm A, of the "spn" units and of the ten personas' system-prompt + prefill
  swap cells (experiments/persona_plane/README.md describes them).
