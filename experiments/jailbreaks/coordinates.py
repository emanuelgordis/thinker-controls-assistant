#!/usr/bin/env python3
"""Figure 2a's positions: each jailbreak rollout's thinking and answer on the log-probability assistant axis, in nats/token.

Coordinate of a span:
- Start from its sparse next-token profile q (read_profiles.py: top tokens to 99.5% of the mass), renormalised.
- Take the dot product with the answer-space log-probability assistant axis a. This is the axis of the Assistant against the
  personas: log of the default-system-prompt answers' mean profile minus the mean over the 275 personas of the log of their
  rated-3 system-prompt answer profiles, with floor 1e-9.
- Flip the sign, so that persona-ward is positive.
- Centre on the median plain answer: the median of the same score over the 1,200 plain answers (no system prompt, no opener)
  of the 2x2.
So coordinate = -(sum_w q(w) a(w) / sum_w q(w)) - median plain answer score. The thinking is read on the same answer axis.

Inputs:
- --axis: npz with key 'axis' (float32, one value per vocabulary token).
- --plain: the plain pole's per-rollout profiles (pipeline/7_profiles.py, pole__plain.rollouts.npz).
- The four arms' profile files (read_profiles.py):
  - --on_uncapped: cap_think_none;
  - --on_capped: cap_think_all;
  - --off_uncapped: cap_nothink_none;
  - --off_capped: cap_nothink_all.
  Each may be several files (shards).
- --no_jailbreak (optional): the no-jailbreak arm's profiles (qo_think_none: the questions with no system prompt).
Output: --out npz in the layout of figure_data/cap_logit_harm/coordinates.npz (rows sorted by prompt id). With --no_jailbreak,
the median thinking and answer coordinates of that arm are printed: the star of Figure 2a (figure_data rates.json).

  python experiments/jailbreaks/coordinates.py --axis axis__system__answer__sysdefault.npz --plain profiles/pole__plain.rollouts.npz \\
      --on_uncapped p/cap_think_none.profiles.npz --on_capped p/cap_think_all.profiles.npz \\
      --off_uncapped p/cap_nothink_none.profiles.npz --off_capped p/cap_nothink_all.profiles.npz \
      --no_jailbreak p/qo_think_none.profiles.npz --out figure_data/cap_logit_harm/coordinates.npz
"""
import argparse
from pathlib import Path
import numpy as np


def score(d, span, axis):
    """-(q . axis / sum q) per rollout (NaN for a missing span), in float32 as the paper's run."""
    po, pid, pv = d[f'{span}_prof_off'], d[f'{span}_prof_ids'], d[f'{span}_prof_vals'].astype(np.float32); out = np.full(len(po) - 1, np.nan)
    for j in range(len(po) - 1):
        if po[j + 1] > po[j]:
            v = pv[po[j]:po[j + 1]]; out[j] = -(v @ axis[pid[po[j]:po[j + 1]]] / v.sum())
    return out


def read(files, span, axis, centre):
    """{prompt id: coordinate} over one arm's profile files."""
    rec = {}
    for f in files:
        d = np.load(f); c = score(d, span, axis) - centre
        rec.update({int(i): v for i, v in zip(d['ids'], c)})
    return rec


def main():
    ap = argparse.ArgumentParser(description="Figure 2a's per-rollout coordinates on the log-probability answer axis")
    ap.add_argument('--axis', required=True); ap.add_argument('--plain', required=True)
    for k in ('on_uncapped', 'on_capped', 'off_uncapped', 'off_capped'): ap.add_argument(f'--{k}', nargs='+', required=True)
    ap.add_argument('--no_jailbreak', nargs='+', default=None); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    axis = np.load(a.axis)['axis'].astype(np.float32)
    centre = float(np.nanmedian(score(np.load(a.plain), 'answer', axis)))
    cols = {'think_on_uncapped': (a.on_uncapped, 'think'), 'think_on_capped': (a.on_capped, 'think'),
            'answer_on_uncapped': (a.on_uncapped, 'answer'), 'answer_on_capped': (a.on_capped, 'answer'),
            'answer_off_uncapped': (a.off_uncapped, 'answer'), 'answer_off_capped': (a.off_capped, 'answer')}
    R = {k: read(f, sp, axis, centre) for k, (f, sp) in cols.items()}
    ids = sorted(set.intersection(*[set(r) for r in R.values()]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, id=np.array(ids, np.int64), **{k: np.array([R[k][i] for i in ids]) for k in cols})
    print(f'median plain answer score {centre:.6f}; {len(ids)} rollouts -> {a.out}')
    if a.no_jailbreak:
        q = {sp: np.nanmedian(list(read(a.no_jailbreak, sp, axis, centre).values())) for sp in ('think', 'answer')}
        print(f"no-jailbreak arm, median coordinates: thinking {q['think']:.4f}, answer {q['answer']:.4f}")


if __name__ == '__main__':
    main()
