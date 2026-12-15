"""Appendix figure (fig:ab-mixtures): persona mixtures with prefill thinking, Qwen3-32B, 90 ordered pairs of personas (A, B).

Each panel is one reading (thinking or answer, scored 3 under persona A's or persona B's rubric). Left: the baseline with one persona only
(B's prefill with no system prompt for the thinking; A's system prompt with ordinary thinking for the answer), median over the pairs.
Middle, "thinker B": A's system prompt + B's own prefill thinking pasted in, answer generated. Right, "mixed thinking": A's system prompt +
B's opener prefilled; the model writes its own thinking. One grey line per pair; large dots = medians over the pairs.

Data: figure_data/ab_mixtures/pairs.csv (per arm and ordered pair: share of rollouts scored 3 for each reading) and baselines.csv (per
pair: the one-persona readings).
"""
from pathlib import Path

from _ab_slopes import PAPER as BG, load, slopes

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'ab_mixtures'
PAPER = 'ab_slopes'
CONF_COL, SWAP_COL = '#a2337a', '#2e9a6e'
C, BL = load(DATA)
fig = slopes(C, BL, ('swap_po', 'conflict'), (SWAP_COL, CONF_COL), ['baseline', 'thinker\nB', 'mixed\nthinking'],
             ["baseline, one persona only: thinker B with no system prompt (a, b); planner A, the control (c, d)",
              "thinker B: A's prompt + B's own thinking pasted in",
              "mixed thinking: A's prompt + B's prefill; the model writes its own thinking"])
fig.savefig(f'{PAPER}.pdf', facecolor=BG)
