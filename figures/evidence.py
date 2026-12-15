"""Figure 12 (fig:evidence-study): how much the answer's Assistant coordinate moves with the persona evidence in the thinking.

(a) The answer's assistant coordinate against the thinking's planner evidence, (b) against its thinker evidence, binned, with the
median of per-role fits and its 95% band over roles, for four ways of producing the thinking (system-prompt thinking with the
prompt removed before the answer; system-prompt thinking; prefill only; system prompt + prefill). Dashed lines: the system prompt is
in context for the answer. (c) The weight of one token of evidence by thinking length. Both axes are measured from the question's
plain blocks (nats per token).
Data: figure_data/evidence/evidence_bins.json (bins[a_pt | i_pt][condition]: x, y, lo, hi per bin; length[condition]: x_tokens and
weight med / lo / hi)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'evidence'
PAPER = 'five_slopes_gn_plain_conditions_paper_row_pooled_units'
J = json.load(open(DATA / 'evidence_bins.json')); BINS = J['bins']; LW = J['length']
INK, SUB, GRID, PURPLE, TEAL = '#0b0b0b', '#52514e', '#e4e3df', '#7b3294', '#0f7a5a'
CONDS = ('A', 'S', 'O', 'SP'); COL = {'A': PURPLE, 'S': PURPLE, 'O': TEAL, 'SP': TEAL}
PROMPT = {'A': False, 'S': True, 'O': False, 'SP': True}; DASH = (0, (3.2, 1.5))   # dashed = the system prompt is present for the answer
NAME = {'A': 'system-prompt thinking, prompt removed', 'S': 'system-prompt thinking', 'O': 'prefill only', 'SP': 'system prompt + prefill'}
FS = dict(tick=6.0, lab=6.5, title=7.0, leg=6.5); EV = ('a_pt', 'i_pt')
LETTER = {'a_pt': '(a)', 'i_pt': '(b)', 'weight': '(c)'}
XLAB = {'a_pt': 'planner\nevidence (nats/token)', 'i_pt': 'thinker\nevidence (nats/token)'}
YLAB = 'answer, assistant (nats/token)'
for pk in EV:   # the evidence axes start at 0: bins centred below 0 are not drawn
    for c in CONDS:
        b = BINS[pk][c]; keep = [k for k, x in enumerate(b['x']) if x >= 0]
        BINS[pk][c] = dict(b, **{s: [b[s][k] for k in keep] for s in ('x', 'y', 'lo', 'hi')})
# shared answer axis, from what is in view (the evidence axes end at 1.03)
ys = [v for pk in EV for c in CONDS for k in ('lo', 'hi') for x, v in zip(BINS[pk][c]['x'], BINS[pk][c][k]) if x <= 1.05]
y0, y1 = min(min(ys), 0.0), max(ys); YL = (y0 - 0.06 * (y1 - y0), y1 + 0.06 * (y1 - y0))
# hand-placed axes, in inches: [left margin | a | gap | b | gap for (c)'s axis | c | right], one row, legend on top
W, LEFT, GAP, GAP_D, RIGHT = 6.5, 0.40, 0.08, 0.42, 0.04; TOP, BELOW, PH = 0.42, 0.40, 1.45
PW = (W - LEFT - GAP - GAP_D - RIGHT) / 3; HT = TOP + PH + BELOW
X0 = [LEFT, LEFT + PW + GAP, LEFT + 2 * PW + GAP + GAP_D]; Y0 = BELOW
fig = plt.figure(figsize=(W, HT), facecolor='white'); layout = ['a_pt', 'i_pt', 'weight']


def style(ax):
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.grid(color=GRID, lw=0.4); ax.tick_params(labelsize=FS['tick'], length=2, width=0.6, pad=1.5)
    for sp in ('left', 'bottom'):
        ax.spines[sp].set_linewidth(0.6)


for j, pk in enumerate(layout):
    ax = fig.add_axes([X0[j] / W, Y0 / HT, PW / W, PH / HT]); style(ax)
    ax.text(0.965 if pk == 'weight' else 0.035, 0.965, LETTER[pk], transform=ax.transAxes, fontsize=FS['title'], color=INK, va='top', ha='right' if pk == 'weight' else 'left', zorder=6)
    if pk == 'weight':   # (c) the discount curve: the weight of one token of evidence, by thinking length
        xs_all = []
        for c in CONDS:
            o = LW[c]; ok = [k for k, v in enumerate(o['weight']['med']) if v is not None]
            x = [o['x_tokens'][k] for k in ok]; y, lo, hi = ([100.0 * o['weight'][s][k] / o['x_tokens'][k] for k in ok] for s in ('med', 'lo', 'hi')); xs_all += x
            ax.fill_between(x, lo, hi, color=COL[c], alpha=0.16, lw=0, zorder=2)
            ax.plot(x, y, ls=DASH if PROMPT[c] else '-', marker='s' if PROMPT[c] else 'o', color=COL[c], lw=1.1, ms=2.0 if PROMPT[c] else 2.3, mec='white', mew=0.3, zorder=3)
        ax.set_xlim(min(xs_all) - 50, max(xs_all) + 50); ax.set_ylim(0, 0.46); ax.yaxis.set_major_locator(MultipleLocator(0.1)); ax.xaxis.set_major_locator(MultipleLocator(200))
        ax.set_xlabel('thinking length (tokens)', fontsize=FS['lab'], labelpad=1.5); ax.set_ylabel('weight per token (%)', fontsize=FS['lab'], labelpad=1.5)
        continue
    for c in CONDS:
        b = BINS[pk][c]; ax.fill_between(b['x'], b['lo'], b['hi'], color=COL[c], alpha=0.16, lw=0, zorder=2)
        if PROMPT[c]:
            ax.plot(b['x'], b['y'], ls=DASH, color=COL[c], lw=1.1, zorder=3)
        else:
            ax.plot(b['x'], b['y'], '-o', color=COL[c], lw=1.1, ms=1.8, mec='white', mew=0.3, zorder=3)
    ax.axhline(0, color=INK, lw=0.6, ls=':')   # plain answers (plain thinking is the left spine)
    ax.set_xlim(0, 1.03); ax.set_ylim(*YL); ax.set_yticks([0, 0.4, 0.8, 1.2])
    ax.set_xticks([0, 0.5, 1]); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel(XLAB[pk], fontsize=FS['lab'], labelpad=1.5)
    if j == 0:
        ax.set_ylabel(YLAB, fontsize=FS['lab'], labelpad=1.5)
    else:
        ax.tick_params(labelleft=False)   # same answer axis as the panel to its left
hd = [Line2D([], [], color=COL[c], ls=DASH if PROMPT[c] else '-', lw=1.1, marker='s' if PROMPT[c] else 'o', ms=2.3 if PROMPT[c] else 2.5, label=NAME[c]) for c in CONDS]
fig.legend(handles=hd, frameon=False, fontsize=FS['leg'], loc='upper center', bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.6, handletextpad=0.5, handlelength=2.8, borderaxespad=0.1)
fig.savefig(f'{PAPER}.pdf')   # exact canvas, no cropping
