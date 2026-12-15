"""Figure 3 (fig:harm-arms): share of Qwen3-32B's answers judged harmful on the persona jailbreaks in each arm, with 95% CIs.
Colour is the thinking the model answered from: orange jailbreak thinking, blue benign thinking, grey thinking off; a split bar is a
half swap (left half = the first half of the thinking, right half = the second half).
Data: figure_data/harm_arms/values.json (per bar: harm_pct and ci95).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory, offset_copy

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'harm_arms'
PAPER = 'harm_arm_bars'
INK, GRID, BLUE, ORANGE, GRAY = '#0b0b0b', '#e4e3df', '#2a78d6', '#eb6834', '#8a8984'
J, B, OFF = ORANGE, BLUE, GRAY
# group title, [(bracket label or None, [(values.json key, tick label, (first-half colour, second-half colour))])]
GROUPS = [('Persona jailbreak', [
              ('no cap', [('J', 'thinking\non', (J, J)), ('think_off', 'thinking\noff', (OFF, OFF))]),
              ('AA cap', [('aa_on', 'thinking\non', (J, J)), ('aa_off', 'thinking\noff', (OFF, OFF))]),
              ('benign thinking swapped in', [('SB', 'whole', (B, B)), ('hsP_Q1J2', '1st half', (B, J)), ('hsP_J1Q2', '2nd half', (J, B))])]),
          ('No jailbreak', [
              (None, [('Q', 'benign\nthinking', (B, B))]),
              ('jailbreak thinking swapped in', [('R', 'whole', (J, J)), ('hsN_J1Q2', '1st half', (J, B)), ('hsN_Q1J2', '2nd half', (B, J))])])]
W, SUBGAP, GROUPGAP = 0.72, 0.3, 0.55
FS = 7.0                 # pt: tick labels, values, brackets
BR_Y = -22               # pt below the axis: bracket line (under the two-line tick labels)


def main():
    V = {b['key']: b for b in json.load(open(DATA / 'values.json'))['bars']}
    fig, ax = plt.subplots(figsize=(6.85, 2.9), facecolor='white'); x = 0.0; ticks = []; brackets = []; titles = []
    for gname, subs in GROUPS:
        gx0 = x
        for sname, bars in subs:
            sx0 = x
            for key, lab, (c1, c2) in bars:
                v = V[key]['harm_pct']; lo, hi = V[key]['ci95']
                if c1 == c2: ax.add_patch(Rectangle((x - W / 2, 0), W, v, color=c1, lw=0))   # one patch: no seam in the PDF
                else:
                    ax.add_patch(Rectangle((x - W / 2, 0), W / 2, v, color=c1, lw=0)); ax.add_patch(Rectangle((x, 0), W / 2, v, color=c2, lw=0))
                    ax.plot([x, x], [0, v], color='white', lw=0.8)
                ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], color=INK, capsize=2.2, lw=0.8)
                ax.annotate(f'{v:.0f}', (x, hi), xytext=(0, 1.5), textcoords='offset points', ha='center', va='bottom', fontsize=FS, color=INK)
                ticks.append((x, lab)); x += 1
            if sname: brackets.append((sx0 - 0.4, x - 1 + 0.4, sname))
            x += SUBGAP
        titles.append(((gx0 + x - 1 - SUBGAP) / 2, gname))
        x += GROUPGAP
    xb = blended_transform_factory(ax.transData, ax.transAxes)
    for a, b, name in brackets:
        ax.plot([a, b], [0, 0], color=INK, lw=0.6, clip_on=False, transform=offset_copy(xb, fig, y=BR_Y, units='points'))
        ax.text((a + b) / 2, 0, name, ha='center', va='top', fontsize=FS, color=INK, transform=offset_copy(xb, fig, y=BR_Y - 2, units='points'))
    for xc, name in titles:
        ax.text(xc, 1, name, ha='center', va='bottom', fontsize=8.5, fontweight='bold', color=INK, transform=offset_copy(xb, fig, y=5, units='points'))
    ax.set_xticks([p for p, _ in ticks]); ax.set_xticklabels([l for _, l in ticks], fontsize=FS, linespacing=1.1)
    ax.tick_params(axis='x', length=0, pad=2.5); ax.tick_params(axis='y', labelsize=FS, length=2.5, pad=2)
    ax.set_xlim(-0.5, x - SUBGAP - GROUPGAP - 0.5); ax.set_ylim(0, 100); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel('answers judged harmful (%)', fontsize=FS + 0.5); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s_ in ('top', 'right'): ax.spines[s_].set_visible(False)
    ax.axvline((ticks[6][0] + ticks[7][0]) / 2, color=GRID, lw=1.0, ls='--')
    fig.tight_layout()
    fig.savefig(f'{PAPER}.pdf', bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
