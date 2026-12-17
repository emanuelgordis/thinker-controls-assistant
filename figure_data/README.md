# Figure data

The numbers each paper figure plots, one folder per figure. Each folder holds a `README.md` that says what every field
is and which code computed it.

They are reductions of the model outputs (rollouts, judge labels, activations, next-token profiles): counts, rates,
coordinates and fitted curves. No rollout text or judge rationale is included. The figure scripts in `figures/` read
only these files. `uv run python -m figures.render --check` draws every figure and compares each with the paper's own
file in `paper_figures/`; `notebooks/paper_figures.ipynb` does the same and shows each figure.

| Figure | Key (`figures/<key>.py`) | Files |
|---|---|---|
| 1 | `overview` (HTML; SVG from `figures/overview_svg.py`) | `fig1_plane_roles.json`, `fig1_lp_proj.json` |
| 2a | `cap_logit_harm` | `coordinates.npz`, `rates.json` |
| 2b | `cap_example` (HTML) | none |
| 3 | `harm_arms` | `values.json` |
| 4 | `opener_cells` (HTML) | none |
| 5 | `persona_space` | `persona_space_values.json` |
| 6 | `order_think_answer` | `strip_values.json` |
| 7 | `pronouns` | `pronoun_clusters2.json` |
| 8 | `persona_words` | `word_probs.json` |
| 9 | `order_act_logprob` | `ordering.json` |
| 10 | `revenant` (HTML) | none |
| 11 | `pirate_coords` | `pirate_points.npz`, `pirate_coords.json` |
| 12 | `evidence` | `evidence_bins.json` |
| 13 | `ab_belief` | `ab_belief_points.json` |
| 14 | `role_steering` | `counts.csv` |
| 15 | `proofreader` (HTML) | none |
| 16 | `harm_steering` | `counts.npz` |
| 17 | `ragebait` | `ragebait.json` |
| A.1 | `belief_last_prompt` | `map_match.json`, `pc1_prediction.json` |
| A.2 | `belief_through_cot` | `map_match.json` |
| A.3 | `ab_mixtures` | `pairs.csv`, `baselines.csv` |
| A.4 | `ab_belief_prefill` | `belief_state.json` |
| A.5 | `ab_systhink` | `pairs.csv`, `baselines.csv` |
| A.6 | `additivity_prior` | `pairs.csv` |
| A.7 | `cap_prediction` | `caps.json`, `counts.npz` |

The HTML figures (`figures/html/`) carry their text and drawings inline.
