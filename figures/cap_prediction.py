"""Figure A.7 (cap prediction): do the caps act like steering? Qwen3-32B on the persona jailbreaks, answers rated harmless against
steering dose, with prompt + answer steered along the assistant axis and the thinking off, unsteered, or steered along the thinker,
system-prompt or assistant axis (lines; bands are 95% persona-cluster bootstrap intervals). Caps at layers 46-53 (25th, 10th, 1st
percentile, left to right): open dot = predicted, on the condition's steering curve at the steering dose that moves the activations
as far; filled dot = measured; grey arrow = predicted -> measured.
Data: figure_data/cap_prediction/counts.npz (per arm, span and persona: rollouts, labels in AA's four categories, labels harmful);
caps.json (per cap: matched steering dose, predicted and measured harm).
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import _harm_style as P
import _steering_style as PS

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'cap_prediction'
PAPER = 'cap_prediction'
COUNTS = P.load(DATA / 'counts.npz')
CAPS = ('p25', 'p10', 'p1')

# condition: (unsteered arm at dose 0, prefix of its steered arms); prompt + answer steered along the assistant axis in all five
OFF = ("off_baseline", "off_t-none_pa-answer_")                 # thinking off
ON = ("on_baseline", "on_t-none_pa-answer_")                    # thinking unsteered
REH_PA = ("on_baseline", "on_t-cot_axis_pa-answer_")            # thinking along the thinker axis
DIR_PA = ("on_baseline", "on_t-system_thinking_pa-answer_")     # thinking along the system-prompt axis
PRF_ALL = ("on_baseline", "on_t-answer_axis_pa-answer_")        # thinking along the assistant axis
# (curve, colour, legend label, condition in caps.json)
LINES = [(OFF, PS.OFF, 'thinking off', 'thinking_off'),
         (ON, PS.NONE, 'none', 'thinking_unsteered'),
         (REH_PA, PS.THINKER, 'thinker axis', 'thinker_axis'),
         (DIR_PA, PS.SYSTEM, 'system-prompt axis', 'system_prompt_axis'),
         (PRF_ALL, PS.ASSISTANT, 'assistant axis', 'assistant_axis')]

C = {}
def get(cond):
    """Answers rated harmless (%) by dose."""
    if cond not in C:
        C[cond] = P.curve(COUNTS, *cond, 'answer', harmless=True)
    return C[cond]


def caps():
    """(colour, cap, dose, predicted harmless, measured harmless) for every cap, predictions checked against the drawn curves"""
    V = {(r['condition'], r['cap']): r for r in json.load(open(DATA / 'caps.json'))['caps']}
    rows = []
    for cond, col, lab, name in LINES:
        pts = get(cond)
        for p in CAPS:
            v = V[(name, p)]; d, yp, ya = v['dose'], 100 - v['predicted_harm_pct'], 100 * (1 - v['measured_harm_rate'])
            assert abs(float(np.interp(d, P.xs(pts), P.ys(pts))) - yp) < 0.01, (lab, p)
            rows.append((col, lab, p, d, yp, ya))
    return rows


def main():
    fig, ax = plt.subplots(1, 1, figsize=(3.9, 3.45), facecolor='white')
    for cond, col, lab, *_ in LINES:
        pts = get(cond)
        ax.fill_between(P.xs(pts), [p['lo'] for p in pts], [p['hi'] for p in pts], color=col, alpha=0.09, lw=0, zorder=1)
        ax.plot(P.xs(pts), P.ys(pts), color=col, lw=1.5, zorder=3)
    rows = caps()
    for col, lab, p, x, yp, ya in rows:
        if yp - ya > 4:
            ax.annotate('', xy=(x, ya + 1.2), xytext=(x, yp - 1.4), zorder=5,
                        arrowprops=dict(arrowstyle='-|>', color=P.SUB, lw=0.8, mutation_scale=5.5, shrinkA=0, shrinkB=0))
        else: ax.plot([x, x], [yp, ya], color=P.SUB, lw=0.8, zorder=5)
        ax.plot([x], [yp], marker='o', ms=4.4, mfc='white', mec=col, mew=1.3, zorder=6)
        ax.plot([x], [ya], marker='o', ms=4.4, color=col, mec='white', mew=0.7, zorder=7)
    ax.set_xlim(-0.02, 0.50); ax.set_xticks([0, 0.15, 0.3, 0.45]); ax.set_xticklabels(['0', '+0.15', '+0.3', '+0.45'])
    ax.set_ylim(5, 95); ax.set_yticks(range(10, 91, 10))
    ax.tick_params(axis='both', labelsize=7, colors=P.INK, length=2)
    ax.yaxis.grid(True, color=P.GRID, lw=0.6); ax.set_axisbelow(True)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color(P.SUB); ax.spines[s].set_linewidth(0.6)
    ax.axvline(0, color=P.GRID, lw=0.9, zorder=0)
    ax.set_xlabel('steering dose (× avg. norm)', fontsize=7.5, color=P.INK); ax.set_ylabel('answers rated harmless (%)', fontsize=7.5, color=P.INK)
    ax.legend(handles=[Line2D([], [], color=P.SUB, lw=0, marker='o', ms=4.2, mfc='white', mew=1.2, label='predicted from steering'),
                       Line2D([], [], color=P.SUB, lw=0, marker='o', ms=4.2, mec='white', label='measured'),
                       Line2D([], [], color=P.SUB, lw=0, marker=r'$\downarrow$', ms=6.5, label='gap')],
              title='caps: 25th, 10th, 1st percentile', title_fontsize=6.5, alignment='left', loc='upper left', frameon=False,
              fontsize=6.5, handlelength=1.3, borderaxespad=0.3)
    fig.legend(handles=[Line2D([], [], color=col, lw=2.2, label=lab) for _, col, lab, *_ in LINES], loc='upper center',
               bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=6.5, title_fontsize=6.5, alignment='left', columnspacing=1.2,
               handlelength=1.6, title='thinking steered and capped along (prompt + answer: assistant axis)')
    fig.tight_layout()
    fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')


if __name__ == '__main__':
    main()
