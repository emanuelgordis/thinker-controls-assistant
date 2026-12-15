"""Shared panel-b lines and legends for the two steering figures (role_steering.py, harm_steering.py). Colour = the direction the
thinking is steered along (the same colour as that direction's path in panel a); line style = whether prompt + answer are also steered
along the assistant axis (dashed, squares) or left unsteered (solid, circles). Two legends: colour and line style."""
from matplotlib.lines import Line2D

THINKER, SYSTEM, ASSISTANT, PLANNER = '#0f6b4f', '#8e44ad', '#00b8d9', '#ffb000'   # panel a's path colours
# 'none' (thinking unsteered) has its own colour so that black is used only by the line-style key.
NONE, OFF = '#d55e00', '#8a8984'                                                    # thinking unsteered / thinking off
KEY = '#1a1a1a'                                                                     # line-style key samples (black)
COLOR_KEY = [(THINKER, 'thinker axis'), (SYSTEM, 'system-prompt axis'), (ASSISTANT, 'assistant axis'), (PLANNER, 'planner axis'),
             (NONE, 'none'), (OFF, 'thinking off')]
DASH = (0, (3.6, 1.8))

def lines(ax, conds, get, xs, ys):
    """conds: (cond, colour, prompt_answer_steered). Dashed + squares when prompt + answer are also steered."""
    for cond, col, pa in conds:
        pts = get(cond, 'answer')
        ax.fill_between(xs(pts), [p['lo'] for p in pts], [p['hi'] for p in pts], color=col, alpha=0.09, lw=0, zorder=1)
        if pa: ax.plot(xs(pts), ys(pts), color=col, lw=1.4, ls=DASH, marker='s', ms=3.3, mec='white', mew=0.6, zorder=3)
        else: ax.plot(xs(pts), ys(pts), color=col, lw=1.6, ls='-', marker='o', ms=3.8, mec='white', mew=0.7, zorder=4)

def legends(fig, keys=None, x1=0.40, x2=0.83, y=0.02):
    kw = dict(loc='upper center', frameon=False, fontsize=6.8, title_fontsize=6.8, alignment='left')
    ck = [Line2D([], [], color=c, lw=2.4, label=l) for c, l in (keys or COLOR_KEY)]
    fig.add_artist(fig.legend(handles=ck, bbox_to_anchor=(x1, y), ncol=3, title='direction steered on the thinking', columnspacing=1.4,
                              handlelength=1.6, **kw))
    sk = [Line2D([], [], color=KEY, lw=1.6, ls='-', marker='o', ms=3.8, mec='white', label='unsteered'),
          Line2D([], [], color=KEY, lw=1.4, ls=DASH, marker='s', ms=3.3, mec='white', label='steered along the assistant axis')]
    fig.legend(handles=sk, bbox_to_anchor=(x2, y), ncol=1, title='prompt + answer', handlelength=2.6, **kw)
