#!/usr/bin/env python3
"""Figure 1, top: planner and thinker personas on the persona plane, and the thinking projected on the assistant space.

Activations at layer 32 (role vectors of pipeline/4_vectors.py: mean over rollouts judged 3):
  assistant space  PCA of the 275 roles' system / answer vectors, PC1-2, each signed toward the assistant role's answer;
                   coordinates = projection of (x - role mean) on the PC (pc) and its cosine (cos)
  the Thinker      o_t = the assistant role's system / think vector (the Assistant's thinking)
  persona plane    for each role's think vector t: planner = -(t - o_t) . planner_axis, thinker = -(t - o_t) . thinker_axis
                   (vectors/qwen3-32b/directions_L32.pt)
  planner personas each role's thinking and answer under its system prompt (system cell)
  thinker personas each role's thinking and answer after its opener (prefill_only cell)
  examples         the demon's two example rollouts of the figure (system pos_p2_q5, prefill_only pos_p0_q5), per rollout

Inputs:  --run (2x2 outputs: vectors, and the demon's activation archives or the layer-32 files of
         experiments/activation_rows.py), --directions
Output:  --out JSON = figure_data/overview/fig1_plane_roles.json; figures/overview_svg.py draws it with fig1_lp_proj.json.
Run (CPU, from the repo root; torch):  python experiments/persona_space/fig1_plane_roles.py
"""
import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_space.logprob_space import role_list

RUN = REPO / 'outputs/qwen3-32b/2x2'; L = 32
EXAMPLES = (('system', 'pos_p2_q5'), ('prefill_only', 'pos_p0_q5'))


def build(run, directions, roles):
    import torch
    from experiments.activation_rows import rows
    D = torch.load(directions, map_location='cpu', weights_only=False)['vectors']
    cot, vnew = D['thinker_axis'].double().reshape(-1), D['planner_axis'].double().reshape(-1)
    vec = lambda c, s, r: torch.load(Path(run) / c / 'vectors' / s / f'{r}.pt', map_location='cpu', weights_only=False)['vector'].double()[L]
    AA = torch.stack([vec('system', 'answer', r) for r in roles]); ma = AA.mean(0)
    U, S, Vt = torch.linalg.svd(AA - ma, full_matrices=False); Pa = Vt[:2]
    asst = vec('system', 'answer', 'assistant'); Pa = Pa * torch.sign((asst - ma) @ Pa.T)[:, None]
    o_t = vec('system', 'think', 'assistant')
    pc = lambda x: [float(v) for v in (x - ma) @ Pa.T]
    cs = lambda x: [float(v) / float((x - ma).norm()) for v in (x - ma) @ Pa.T]
    place = lambda t, a: dict(planner=float(-(t - o_t) @ vnew), thinker=float(-(t - o_t) @ cot), think_in_a=pc(t), ans=pc(a), think_cos=cs(t), ans_cos=cs(a))
    out = dict(asst_ans=pc(asst), thinker_in_a=pc(o_t), roles_a={r: pc(AA[i]) for i, r in enumerate(roles)},
               asst_cos=cs(asst), thinker_cos=cs(o_t), roles_a_cos={r: cs(AA[i]) for i, r in enumerate(roles)})
    for kind, c in (('planner', 'system'), ('thinker', 'prefill_only')):
        d = {}
        for r in roles:
            if r == 'assistant': continue
            try: t, a = vec(c, 'think', r), vec(c, 'answer', r)
            except FileNotFoundError: continue
            d[r] = place(t, a)
        out[kind] = d
    ex = {}
    for c, k in EXAMPLES:
        t = rows(run, c, 'think', 'demon', L)[k].double()   # the full archive, or the layer file of the Hugging Face dataset
        a = rows(run, c, 'answer', 'demon', L)[k].double()
        ex[f'{c}/{k}'] = place(t, a)
    out['examples'] = ex
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', default=str(RUN))
    ap.add_argument('--directions', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/fig1_plane_roles.json'))
    a = ap.parse_args()
    out = build(a.run, a.directions, role_list(a.roles))
    print('planner personas', len(out['planner']), '| thinker personas', len(out['thinker']), '| Assistant on PC1-2', [round(x, 1) for x in out['asst_ans']])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, 'w')); print('wrote', a.out)


if __name__ == '__main__':
    main()
