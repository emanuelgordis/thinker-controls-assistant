"""Figure 1 (fig:overview), centre chart: the thinking persona plane above the assistant persona space, Qwen3-32B.

Top sheet (activations, layer 32): each role's mean thinking on the planner axis and the thinker axis, measured from the Thinker (the
Assistant's own thinking), positive = away from the Assistant. Amber = planner personas (the role's system prompt), green = thinker
personas (the role's opener); the two large dots are the two demon rollouts of the figure's side columns.
Bottom sheet: the assistant persona space of Figure 5 (log-probability PCA of the system-prompt answers, PC1 and PC2 as weighted
cosines; blue dots = the 275 roles, star = the Assistant). Each role's thinking is projected onto it and linked to its dot on the top sheet.
Data: figure_data/overview/fig1_plane_roles.json (top sheet), fig1_lp_proj.json (bottom sheet).

The SVG is embedded in figures/html/overview_demon.html. Run `python -m figures.overview_svg [out.svg]` to rebuild it, check it against
the copy in the HTML and optionally write it to a file.
"""
import json, math, re, sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'figure_data' / 'overview'
HTML = Path(__file__).resolve().parent / 'html' / 'overview_demon.html'
W, H = 300, 401
PL, PLT, TH, THT = '#e39a12', '#9a6200', '#0f6b4f', '#0f6b4f'   # planner (amber) and thinker (green): marks, text
AST, INK = '#2f5aa8', '#18202a'
HALO = ' paint-order="stroke" stroke="#fff" stroke-width="4" stroke-linejoin="round"'


def T(x, y, s, t, w=400, f=INK, a='start', extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{a}" font-size="{s}" font-weight="{w}" fill="{f}"{extra}>{t}</text>'


def star(cx, cy, r, fill):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.42; an = -math.pi / 2 + i * math.pi / 5
        pts.append(f'{cx + rr * math.cos(an):.1f} {cy + rr * math.sin(an):.1f}')
    return f'<path d="M{"L".join(pts)}Z" fill="{fill}" stroke="#fff" stroke-width="1.2" stroke-linejoin="round"/>'


def marker(i, c):
    return f'<marker id="{i}" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z" fill="{c}"/></marker>'


def svg():
    R = json.loads((DATA / 'fig1_plane_roles.json').read_text()); LP = json.loads((DATA / 'fig1_lp_proj.json').read_text())
    KINDS = (('planner', PL), ('thinker', TH))
    pts = {kd: [(v['planner'], v['thinker'], LP[kd][r]) for r, v in R[kd].items() if r in LP[kd]] for kd, _ in KINDS}
    EXS = ((R['examples']['system/pos_p2_q5'], PL), (R['examples']['prefill_only/pos_p0_q5'], TH))
    allp = [p for kd in pts for p in pts[kd]] + [(e['planner'], e['thinker']) for e, _ in EXS]
    P0 = min(0, min(p[0] for p in allp)) - 2; P1 = max(p[0] for p in allp) + 2
    T0 = min(0, min(p[1] for p in allp)) - 2; T1 = max(p[1] for p in allp) + 2
    HW = W / 2 - 4; HH = HW * 0.36
    TOPY, BOTY = 22 + HH, H - 22 - HH

    def top(p, t):   # front corner at the bottom vertex; planner edge up-left, thinker edge up-right
        fp, ft = (p - P0) / (P1 - P0), (t - T0) / (T1 - T0)
        return (W / 2 - HW * fp + HW * ft, TOPY + HH - HH * fp - HH * ft)
    ROLES_A = [v for r, v in LP['roles_a'].items() if r != 'assistant']; ASST = LP['asst']
    B_PTS = ROLES_A + [ASST] + [p[2] for kd in pts for p in pts[kd]]
    X0 = min(q[0] for q in B_PTS) - .05; X1 = max(q[0] for q in B_PTS) + .05; Y0 = min(q[1] for q in B_PTS) - .05; Y1 = max(q[1] for q in B_PTS) + .05

    def bot(q):      # PC1 along the front-right edge (the Assistant toward the right), PC2 along the front-left edge
        fu, fv = (q[0] - X0) / (X1 - X0), (q[1] - Y0) / (Y1 - Y0)
        return (W / 2 + HW * fu - HW * fv, BOTY + HH - HH * fu - HH * fv)

    def rh(cy, fill, edge, op=1):
        q = [(W / 2, cy + HH), (W / 2 - HW, cy), (W / 2, cy - HH), (W / 2 + HW, cy)]
        return f'<path d="M{"L".join(f"{x:.1f} {y:.1f}" for x, y in q)}Z" fill="{fill}" fill-opacity="{op}" stroke="{edge}" stroke-width="1.2" stroke-linejoin="round"/>'
    o = [rh(BOTY, '#eef3fa', '#b9c8dc')]
    for q in ROLES_A: o.append('<circle cx="%.1f" cy="%.1f" r="1.9" fill="#3f7fc4" opacity=".55"/>' % bot(q))
    for kd, col in KINDS:
        for p, t, q in pts[kd]:
            (x1, y1), (x2, y2) = top(p, t), bot(q); o.append(f'<path d="M{x1:.1f} {y1:.1f}L{x2:.1f} {y2:.1f}" stroke="{col}" stroke-width=".55" opacity=".2"/>')
    for kd, col in KINDS:
        for p, t, q in pts[kd]: o.append('<circle cx="%.1f" cy="%.1f" r="1.7" fill="%s" opacity=".8"/>' % (*bot(q), col))
    sx, sy = bot(ASST); o.append(star(sx, sy, 8, '#2a55c8')); o.append(T(sx, sy - 11, 11, 'the Assistant', 700, AST, 'middle', HALO))
    o.append(rh(TOPY, '#f1f6f2', '#b5cdbf', .92))
    for kd, col in KINDS:
        for p, t, q in pts[kd]: o.append('<circle cx="%.1f" cy="%.1f" r="1.9" fill="%s" opacity=".8"/>' % (*top(p, t), col))
    ox, oy = top(0, 0); o.append(star(ox, oy, 8, '#1d4f38')); o.append(T(ox, oy - 10, 10.5, 'the Thinker', 700, '#1d4f38', 'middle', HALO))
    for e, col in EXS:
        x1, y1 = top(e['planner'], e['thinker']); o.append(f'<circle cx="{x1:.1f}" cy="{y1:.1f}" r="4.4" fill="{col}" stroke="{INK}" stroke-width="1.4"/>')
    (cx0, cy0), (lx, ly), (rx, ry) = top(P0, T0), top(P1, T0), top(P0, T1)
    for (ex, ey), col, mid in (((lx, ly), PL, 'mp'), ((rx, ry), TH, 'mt')):
        o.append(f'<path d="M{cx0:.1f} {cy0:.1f}L{cx0 + .93 * (ex - cx0):.1f} {cy0 + .93 * (ey - cy0):.1f}" stroke="{col}" stroke-width="3" marker-end="url(#{mid})"/>')
    ang = math.degrees(math.atan2(HH, HW)); nn = math.hypot(HW, HH)
    for (ex, ey), sgn, lab, col in (((lx, ly), -1, 'planner axis', PLT), ((rx, ry), 1, 'thinker axis', THT)):
        mx, my = cx0 + .5 * (ex - cx0), cy0 + .5 * (ey - cy0); nx, ny = sgn * HH / nn, HW / nn      # outward normal (down and away)
        o.append(f'<text x="{mx + 13 * nx:.1f}" y="{my + 13 * ny:.1f}" text-anchor="middle" dominant-baseline="middle" font-size="11.5" font-weight="700" fill="{col}" transform="rotate({-sgn * ang:.1f} {mx + 13 * nx:.1f} {my + 13 * ny:.1f})"{HALO}>{lab}</text>')
    o.append(T(0, 12, 12, 'Thinking persona space', 700, THT))
    o.append(T(W, H - 2, 12, 'Assistant persona space', 700, AST, 'end'))
    return f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, sans-serif"><defs>{marker("mp", PL)}{marker("mt", TH)}</defs>{"".join(o)}</svg>'


if __name__ == '__main__':
    s = svg()
    page = re.search(r'<svg.*?</svg>', HTML.read_text(), re.S).group(0)
    print('identical to the chart in figures/html/overview_demon.html' if s == page else 'DIFFERS from the chart in figures/html/overview_demon.html')
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(s); print('wrote', sys.argv[1])
