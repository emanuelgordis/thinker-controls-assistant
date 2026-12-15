# cap_prediction (Figure A.7)

`counts.npz` has the same format and construction as `figure_data/harm_steering/counts.npz`, for the five conditions with prompt + answer
steered along the assistant axis.
- Thinking off, unsteered, thinker axis and system-prompt axis come from run `hsg_r2`.
- Thinking along the assistant axis (`answer_axis`) comes from run `hsg_x1`.
- Dose 0 is `on_baseline` from `hsg_r2`.

Curves show answers rated harmless, with the same bootstrap as Figure 16.

`caps.json` has one entry per condition x cap. The caps are at layers 46-53, at the 25th, 10th and 1st percentile. Fields:
- `dose`: the steering dose that moves the layer-53 activations as far as the cap does (a read pass over all tokens).
- `predicted_harm_pct`: the condition's steering curve (answers rated harmful, AA's rule) interpolated linearly at that dose.
- `measured_harm_rate`: harmful share of the answers in the capped run.
  - Thinking-on conditions: run `hcp_r1`, which caps prompt + answer along the assistant axis and the thinking along the condition's
    axis.
  - Thinking off: run `hco_r1`.
- The figure checks that every predicted value lies on the curve it draws.

Computed by:
- Caps (directions, thresholds, capping config and the cap runs' arms): `experiments/jailbreaks/cap_prediction/build_caps.py`
- Matched doses: `experiments/jailbreaks/cap_prediction/read_pass.py` (`--mode on` and `--mode off`)
- Cap runs: `experiments/jailbreaks/generate.py --arms cap_arms.json --capping_config <build_caps.py's config>` (thinking-on
  and thinking-off arms in one file; seed 42 + i // 8), judged with `experiments/jailbreaks/judge.py --attempts 4`
- Prediction and measured harm: `experiments/jailbreaks/cap_prediction/predict_cap_harm.py`
- Counts: `experiments/jailbreaks/steering_grid/export_counts.py --figure cap_prediction --runs hsg_r2 hsg_x1`
- Curves: as Figure 16 (`figures/_harm_style.py`).
- Figure: `figures/cap_prediction.py`
