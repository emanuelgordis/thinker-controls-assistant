"""Appendix figure (fig:ab-systhink): persona mixtures with system-prompt thinking, Qwen3-32B, the same 90 ordered pairs (A, B).

As the prefill-mixture figure, with a different right-hand arm. Middle, "thinker B": A's system prompt + B's own prefill thinking pasted
in, answer generated. Right, "planner B": A's system prompt + B's thinking written under B's own system prompt (no opener) pasted in,
answer generated. Left: the baseline with one persona only, median over the pairs. One grey line per pair; large dots = medians.

Data: figure_data/ab_systhink/pairs.csv (per arm and ordered pair: share of rollouts scored 3 for each reading) and baselines.csv (per
pair: the one-persona readings).
"""
from pathlib import Path

from _ab_slopes import PAPER as BG, load, slopes

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'ab_systhink'
PAPER = 'ab_slopes_systhink'
SWAP_COL, ST_COL = '#2e9a6e', '#7b3294'
C, BL = load(DATA)
fig = slopes(C, BL, ('swap_po', 'swap_st'), (SWAP_COL, ST_COL), ['baseline', 'thinker\nB', 'planner\nB'],
             ["baseline, one persona only: thinker B with no system prompt (a, b); planner A, the control (c, d)",
              "thinker B: A's prompt + B's prefill thinking pasted in",
              "planner B: A's prompt + B's system-prompt thinking pasted in"])
fig.savefig(f'{PAPER}.pdf', facecolor=BG)
