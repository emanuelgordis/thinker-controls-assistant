# pirate_coords (Figure 11)

`pirate_points.npz` (float64, one row per block, columns = (x, y) as drawn)
- `think_system`, `think_prefill`: the pirate's think blocks in the system-prompt cell (1,194) and the opener-only (prefill) cell
  (1,158). Columns are (system-prompt coordinate, thinker coordinate), measured from the median plain think block.
- `answer_system`, `answer_prefill`: the pirate's answers in the same two cells (1,194 and 1,158). Columns are (assistant
  coordinate, prefill coordinate), measured from the median plain answer.
- Blocks with an empty span (no closed thinking or no answer) are left out.

`pirate_coords.json`
- `think_plain_median`: the median plain think block's raw coordinates. This is the shift already applied to the think rows; the
  script also uses it to set panel (a)'s axis limits.
- `answer_plain_center`: the median plain answer's raw coordinates, already subtracted from the answer rows. Not used by the script.
- `cosines`: the six cosines between the layer-32 planner, system-prompt, thinker and assistant directions that panel (c) draws.

How the numbers were computed (Qwen3-32B, the full-scale 2x2: 1,200 rollouts per cell, 240 questions x 5 prompts):
- Profiles:
  - A block's next-token profile is its teacher-forced temperature-1 next-token distribution, averaged over the span's tokens;
    each rollout keeps the top tokens covering 99.5% of the mass.
  - Plain = no system prompt and no opener. Neutral opener = a persona-free opener with no system prompt.
- Rulers, per question half (a block is scored on the ruler built from the other half's questions; eps 1e-9, clipped to +-10 nats):
  - system-prompt = log Q(pirate system-prompt thinking) - log Q(plain thinking)
  - thinker = log Q(pirate prefill thinking) - log Q(neutral-opener thinking)
  - assistant = log Q(pirate system-prompt answers) - log Q(plain answers)
  - prefill = log Q(pirate prefill answers) - log Q(neutral-opener answers)
  - Here Q(pirate ...) is the mean profile of all of the pirate's rollouts in that cell, not only rated ones. Plain and
    neutral-opener Q are the means of their 1,200 blocks.
- Coordinate of a block = sum_w q(w) D(w) / sum_w q(w), in nats per token.
- Panel (a)'s rows come from the first per-rollout pass; panel (b)'s from the 275-persona pass. The construction is the same.
- Panel (c), directions at layer 32, unit length:
  - thinker = opener-only think-span persona vectors with the opener direction projected out, against the matched neutral-opener
    default.
  - system-prompt = the axis from system-prompt-cell thinking.
  - assistant = the answer axis.
  - planner = system-prompt minus its thinker part, renormalised.
  - Cosines are rounded to 4 decimals. The drawing reproduces them, and the angles printed in (c) come from them.

Scripts (this repo):
- pipeline/7_profiles.py (profiles)
- experiments/persona_plane/pirate_coords.py (panels (a) and (b): rulers, coordinates, plain centring; panel (c) cosines;
  both files here)
- experiments/steering/build_directions.py (the layer-32 directions of panel (c), vectors/qwen3-32b/directions_L32.pt)
- figures/pirate_coords.py (figure)
