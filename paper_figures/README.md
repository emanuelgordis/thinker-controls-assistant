# The paper's figures

The file of every figure as the paper includes it: 25 PDFs, copied unchanged from the paper's LaTeX source (as of
2026-12-15) and named as there; `figures/registry.py` maps each to the script that draws it. They are the reference for
`figures/check.py`: `notebooks/paper_figures.ipynb` and `uv run python -m figures.render --check` draw every figure from
`figure_data/` and compare it with its file here, pixel by pixel at 150 dpi.

What made each file (its PDF `Creator` field):

| Made by | Figures |
|---|---|
| matplotlib 3.10.8, the version `pyproject.toml` pins | the other 15 matplotlib figures |
| matplotlib 3.11.2 | `pronoun_clusters2_paper`, `pirate_two_numbers_pair`, `five_slopes_gn_plain_conditions_paper_row_pooled_units`, `ab_belief_mix`, `ab_belief_prefill` |
| headless Chrome (`figures/html/render_html.py`) | the 5 HTML figures |

`persona_space_logprob` computes its coordinates while it draws, so on another machine than the one that made the paper's
file they can come out a few hundred-thousandths of a point apart (2e-5 pt at most on the machine this was checked on);
`figures/check.py` reports that as the same up to rounding (0.01% of pixels, changed by 1 of 255 levels).

Matplotlib 3.10.8 and 3.11.2 place text differently, by under a point, so the five figures made with 3.11.2 differ from
what the pinned version draws by text placement only. Drawn with 3.11.2 they are identical to the files here:

    uv run --with matplotlib==3.11.2 python -m figures.render --check pronouns pirate_coords evidence ab_belief ab_belief_prefill
