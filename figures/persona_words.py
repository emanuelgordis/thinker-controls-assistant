"""Figure 8 (fig:persona-tokens): words the vampire and the pirate persona predict far more than the Assistant does.

Bars are next-token probabilities of fifteen words in Qwen3-32B's thinking: the plain assistant (no system prompt, no opener),
the vampire and the pirate (opener-only thinking rated in role). Six words per persona, then three words both use.
Data: figure_data/persona_words/word_probs.json (words; prob[assistant / vampire / pirate], one value per word)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'persona_words'
PAPER = 'persona_words_bars'
D = json.load(open(DATA / 'word_probs.json'))
WORDS = D['words']; P = {k: np.array(v) for k, v in D['prob'].items()}

INK, SUB, MUTE, GRID, BLUE, ORANGE, GRAY, LGRAY = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#2a78d6', '#eb6834', '#8a8984', '#c9c8c3'
plt.rcParams.update({'font.size': 11.5, 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB})


def clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


fig, ax = plt.subplots(figsize=(8.5, 5.0), facecolor='white'); fig.subplots_adjust(top=0.97, bottom=0.2, left=0.12, right=0.98)
x = np.arange(len(WORDS)); w = 0.8 / 3
for i, (lab, col) in enumerate((('assistant', GRAY), ('vampire', BLUE), ('pirate', ORANGE))):
    ax.bar(x + (i - 1) * w, P[lab], w, color=col, label=lab)
ax.set_yscale('log'); ax.set_yticks([10.0 ** k for k in range(-10, -1, 2)]); ax.set_ylim(1e-11, 1e-1); ax.set_xticks(x)
ax.set_xticklabels([f'"{t.strip()}"' for t in WORDS], fontsize=10.5, color=INK, rotation=35, ha='right')
for lo_, hi, lab in ((-0.5, 5.5, 'vampire uses more'), (5.5, 8.5, 'both use'), (8.5, 14.5, 'pirate uses more')):
    ax.axvspan(lo_, hi, color=GRID, alpha=0.25 if lab == 'both use' else 0, lw=0); ax.text((lo_ + hi) / 2, 2.5e-2, lab, ha='center', fontsize=9.5, color=SUB)
ax.set_ylabel('probability the model predicts this word next'); clean(ax); ax.yaxis.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=10, loc='lower right', bbox_to_anchor=(1, 1), ncol=3)
fig.savefig(f'{PAPER}.pdf', dpi=150, bbox_inches='tight')
