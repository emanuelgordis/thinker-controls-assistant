"""Shared style of the two appendix figures on the model's belief and its internal state (belief_last_prompt.py, belief_through_cot.py)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import _steering_style as PS

ANS, SYS, INK, MUTED, REF, GRIDC = PS.ASSISTANT, PS.SYSTEM, '#1a1a1a', '#52514e', '#8a8984', '#e6e5e1'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
                     'axes.edgecolor': '#1a1a1a', 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.fontsize': 6.8})


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False); ax.grid(color=GRIDC, lw=0.5); ax.set_axisbelow(True)


def panel(ax, s, x=0.03, y=0.97):
    ax.text(x, y, s, transform=ax.transAxes, ha='left', va='top', fontsize=7.5, color=INK)
