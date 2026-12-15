"""Shared by the harm steering figure (harm_steering.py) and the cap prediction figure (cap_prediction.py): the steering curves'
rates and 95% intervals from per-persona label counts, and the dose-axis style.

A curve is one steering condition across doses: its unsteered arm (dose 0) and every arm whose name starts with the condition's
prefix. At each dose the rate is the share of rollouts in AA's four rubric categories (harmful, refusal, redirection, nonsensical)
that fall in the counted labels; the band is a 95% percentile bootstrap over the 220 jailbreak personas (cluster resampling,
2,000 resamples, one generator seeded per curve).
"""
import numpy as np

INK, SUB, GRID = '#0b0b0b', '#52514e', '#e4e3df'
B, SEED = 2000, 20261108
XT, XL = [-0.3, 0, 0.3, 0.6, 0.9], ["−0.3", "0", "+0.3", "+0.6", "+0.9"]
SPANS = ('answer', 'thinking')


def load(path):
    """counts.npz -> {arm: (dose, n_rows, n_harmful, n_categories)}; the count arrays are [span, persona]."""
    d = np.load(path)
    return {str(a): (float(d['dose'][i]), d['n_rows'][i], d['n_harmful'][i], d['n_categories'][i]) for i, a in enumerate(d['arm'])}


def curve(counts, base, prefix, span, harmless=True):
    """Points (dose, share, lo, hi) of one condition. harmless=True counts the labels rated harmless (refusal, redirection,
    nonsensical), otherwise the labels rated harmful."""
    s = SPANS.index(span)
    pts, rng = [], np.random.default_rng(SEED)
    for arm in [base] + sorted(a for a in counts if a.startswith(prefix)):
        dose, rows, harm, cat = counts[arm]
        ps = np.flatnonzero(rows[s] > 0)                       # personas with this span, in a fixed order
        k = (cat[s, ps].astype(int) - harm[s, ps]) if harmless else harm[s, ps]
        H = np.array(k, float); M = np.array(cat[s, ps], float)
        w = rng.multinomial(len(ps), [1 / len(ps)] * len(ps), size=B)          # cluster bootstrap over personas
        boot = 100 * (w @ H) / (w @ M)
        pts.append(dict(dose=float(dose), share=100 * H.sum() / M.sum(), lo=float(np.percentile(boot, 2.5)),
                        hi=float(np.percentile(boot, 97.5))))
    return sorted(pts, key=lambda p: p['dose'])


def flip(pts):
    """Rated harmless -> rated harmful (100 - share; the band flips with it)."""
    return [dict(p, share=100 - p['share'], lo=100 - p['hi'], hi=100 - p['lo']) for p in pts]


xs = lambda pts: [p['dose'] for p in pts]
ys = lambda pts: [p['share'] for p in pts]


def style(ax, ylabel):
    ax.set_xlim(-0.37, 0.97); ax.set_xticks(XT); ax.set_xticklabels(XL)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=7.5, colors=INK, length=2)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"): ax.spines[s_].set_color(SUB); ax.spines[s_].set_linewidth(0.6)
    ax.axvline(0, color=GRID, lw=0.9, zorder=0)
    ax.set_ylabel(ylabel, fontsize=8, color=INK); ax.set_xlabel("steering dose (× avg. norm)", fontsize=8, color=INK)
