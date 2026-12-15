#!/usr/bin/env python3
"""Write the figure files of the mixed-belief figures from belief.py's and state.py's outputs.

  figure_data/ab_belief/ab_belief_points.json (Figure 13): the answers under A's system prompt with A's own thinking (A_alone), B's
      prefill thinking pasted in (swap) and B's system-prompt thinking pasted in (swap_st): per pair belief and layer-47 state;
      r over pairs of B's share of the state with B's share of the belief; median KL residual of the belief fit.
  figure_data/ab_belief_prefill/belief_state.json (appendix figure on the prefill mixtures): the thinking of the mixed and swap arms
      (belief and state), their answers and A_alone's answers (belief); the median belief of B's prefill-only thinking; r of B's
      shares (thinking) for the two arms.

  python experiments/mixtures/belief_export.py --belief outputs/mixtures/belief/belief.csv --state outputs/mixtures/belief/state.json \\
      --out figure_data
"""
import argparse, csv, json, statistics as st
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--belief', required=True); ap.add_argument('--state', required=True); ap.add_argument('--layer', default='47')
    ap.add_argument('--out', required=True, help='folder that gets ab_belief/ and ab_belief_prefill/')
    a = ap.parse_args()
    B = list(csv.DictReader(open(a.belief)))
    R = json.load(open(a.state))['results'][a.layer]
    pts = lambda span, s, state=True: [dict(A=r['A'], B=r['B'], belief=list(r['belief']), **(dict(state=r['w']) if state else {}))
                                       for r in R[span]['rows'] if r['set'] == s and r['belief']]
    resid = lambda span, s: st.median([float(r['resid']) for r in B if r['span'] == span and r['set'] == s])
    out = Path(a.out)
    fig13 = dict(layer=int(a.layer), points={s: pts('answer', s) for s in ('A_alone', 'swap', 'swap_st')},
                 r_B_state_vs_belief={s: R['answer']['summary'][s]['r_wB'] for s in ('swap', 'swap_st')},
                 median_belief_residual_nats={s: resid('answer', s) for s in ('A_alone', 'swap', 'swap_st')})
    (out / 'ab_belief').mkdir(parents=True, exist_ok=True)
    json.dump(fig13, open(out / 'ab_belief' / 'ab_belief_points.json', 'w'), indent=0)
    pre = dict(layer=int(a.layer),
               points={'think/mixed': pts('think', 'mixed'), 'think/swap': pts('think', 'swap'), 'answer/mixed': pts('answer', 'mixed', False),
                       'answer/swap': pts('answer', 'swap', False), 'answer/A_alone': pts('answer', 'A_alone', False)},
               think_B_prefill_alone_median_belief=R['think']['summary']['B_prefill_alone']['median_belief'],
               think_r_state_belief_B={s: R['think']['summary'][s]['r_wB'] for s in ('mixed', 'swap')})
    (out / 'ab_belief_prefill').mkdir(parents=True, exist_ok=True)
    json.dump(pre, open(out / 'ab_belief_prefill' / 'belief_state.json', 'w'), separators=(',', ':'))


if __name__ == '__main__':
    main()
