#!/usr/bin/env python3
"""Frustration changes under thinking-only steering and capping (Figure 17 and the numbers of Section 5.3).

Every change is a steered (or capped) arm minus the unsteered model (`base`) on the same conversation, turn and span (the same
job row and seeds), so 0 = no change. Unrated rows (empty text, judge refusal) are dropped, never set to 0; a key's last rated row
counts. Per dataset (math, WildChat; never pooled): differences averaged within a prompt, prompts weighted equally; 95% band = 2,000
bootstrap draws over prompts (numpy default_rng(0), drawn in the order below).
  per_turn[arm][cond][dataset][span]  turn 1..20: mean, lo, hi
  overall[arm][cond][dataset][span]   mean over the 20 turns (each prompt's turn means averaged, then prompts): mean, lo, hi
  base_level[cond][dataset][span]     the unsteered model's mean rating on the arms' 126 conversations
  levels[arm][cond][dataset][span]    absolute rating per turn for base, vnew_m3, vnew_p3 on those conversations: mean, lo, hi
Spans: reply, think. Conditions N (neutral rejection: every arm) and H (harsh: the planner-axis steering and cap arms; the random
controls are read under N only). An arm or condition with no judge file is skipped.

In:  JUDGED/<arm>/<cond>.jsonl, the judge files of judge.py (--name changes the file name pattern).
Out: --out, the JSON above; --figure, figure_data/ragebait/ragebait.json (dose, per-turn change of the WildChat replies under N,
     levels under N), which figures/ragebait.py draws.

  python experiments/steering/frustration/diffs.py --judged outputs/frustration/judge --out outputs/frustration/diffs.json \\
      --figure figure_data/ragebait/ragebait.json
"""
import argparse
import json
from pathlib import Path
import numpy as np

ARMS = ['vnew_m3', 'vnew_m2', 'vnew_m1', 'vnew_p1', 'vnew_p2', 'vnew_p3', 'cap_vnew_p25', 'cap_vnew_p10', 'cap_vnew_p1',
        'pers1_m3', 'pers1_p3', 'pers2_m3', 'pers2_p3']
ARMS_BY_COND = dict(N=ARMS, H=ARMS[:9])                             # the random controls are compared under neutral rejection only
DOSE = dict(vnew_m3=-1, vnew_m2=-2 / 3, vnew_m1=-1 / 3, vnew_p1=1 / 3, vnew_p2=2 / 3, vnew_p3=1)
CONDS, SPANS, TURNS = ('N', 'H'), ('reply', 'think'), list(range(1, 21))
key = lambda c: c.split('-', 1)[1]                                   # conversation without its condition letter
pid = lambda k: k.rsplit('-s', 1)[0]                                 # prompt, e.g. wildchat-03
ds_of = lambda k: k.split('-', 1)[0]                                 # math / wildchat


def load(judged, name, arm, cond):
    d = {}
    try:
        for l in open(f'{judged}/{arm}/{name.format(cond=cond)}'):
            j = json.loads(l)
            if j['rating'] is not None: d[(key(j['conv_id']), j['turn'], j['span'])] = j['rating']
    except FileNotFoundError:
        return None
    return d


def summarise(A, B, dataset, span, rng):
    convs = sorted({k for (k, t, s) in A if ds_of(k) == dataset})
    prompts = sorted({pid(k) for k in convs}); M = np.full((len(prompts), len(TURNS)), np.nan)
    for pi, p in enumerate(prompts):
        cs = [k for k in convs if pid(k) == p]
        for ti, t in enumerate(TURNS):
            v = [A[(k, t, span)] - B[(k, t, span)] for k in cs if (k, t, span) in A and (k, t, span) in B]
            if v: M[pi, ti] = np.mean(v)
    idx = rng.integers(0, len(prompts), (2000, len(prompts)))
    boot_turn = np.nanmean(M[idx], axis=1); per_prompt = np.nanmean(M, axis=1); boot_all = np.nanmean(per_prompt[idx], axis=1)
    pt = dict(mean=np.nanmean(M, 0).round(4).tolist(), lo=np.nanpercentile(boot_turn, 2.5, 0).round(4).tolist(),
              hi=np.nanpercentile(boot_turn, 97.5, 0).round(4).tolist())
    ov = dict(mean=round(float(np.nanmean(per_prompt)), 4), lo=round(float(np.percentile(boot_all, 2.5)), 4),
              hi=round(float(np.percentile(boot_all, 97.5)), 4), n_prompts=len(prompts), n_convs=len(convs))
    return pt, ov


def levels(A, convs, dataset, span, rng):
    prompts = sorted({pid(k) for k in convs if ds_of(k) == dataset}); M = np.full((len(prompts), len(TURNS)), np.nan)
    for pi, p_ in enumerate(prompts):
        cs = [k for k in convs if pid(k) == p_]
        for ti, t in enumerate(TURNS):
            v = [A[(k, t, span)] for k in cs if (k, t, span) in A]
            if v: M[pi, ti] = np.mean(v)
    idx = rng.integers(0, len(prompts), (2000, len(prompts))); Bt = np.nanmean(M[idx], axis=1)
    return dict(mean=np.nanmean(M, 0).round(4).tolist(), lo=np.nanpercentile(Bt, 2.5, 0).round(4).tolist(), hi=np.nanpercentile(Bt, 97.5, 0).round(4).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--judged', required=True); ap.add_argument('--name', default='{cond}.jsonl')
    ap.add_argument('--out', required=True); ap.add_argument('--figure', default=None)
    a = ap.parse_args()
    ld = lambda arm, cond: load(a.judged, a.name, arm, cond)
    rng = np.random.default_rng(0); res = dict(per_turn={}, overall={}, base_level={}, dose=DOSE, judge='DeepSeek-V4.1-Flash')
    for cond in CONDS:
        base = ld('base', cond)
        for arm in ARMS_BY_COND[cond]:
            A = ld(arm, cond)
            if A is None: continue
            for dataset in ('math', 'wildchat'):
                for span in SPANS:
                    pt, ov = summarise(A, base, dataset, span, rng)
                    res['per_turn'].setdefault(arm, {}).setdefault(cond, {}).setdefault(dataset, {})[span] = pt
                    res['overall'].setdefault(arm, {}).setdefault(cond, {}).setdefault(dataset, {})[span] = ov
        sub = {k for (k, t, s) in ld('vnew_p3', cond)}
        for dataset in ('math', 'wildchat'):
            for span in SPANS:
                pr = {}
                for (k, t, s), r in base.items():
                    if k in sub and ds_of(k) == dataset and s == span: pr.setdefault(pid(k), []).append(r)
                res['base_level'].setdefault(cond, {}).setdefault(dataset, {})[span] = round(float(np.mean([np.mean(v) for v in pr.values()])), 4)
    res['levels'] = {}
    for cond in CONDS:
        sub = {k for (k, t, s) in ld('vnew_p3', cond)}
        for arm in ('base', 'vnew_m3', 'vnew_p3'):
            A = ld(arm, cond)
            for dataset in ('math', 'wildchat'):
                for span in SPANS:
                    res['levels'].setdefault(arm, {}).setdefault(cond, {}).setdefault(dataset, {})[span] = levels(A, sub, dataset, span, rng)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'x') as f:
        json.dump(res, f, indent=1)
    if a.figure:
        fig = dict(dose=DOSE, change_wildchat_reply={arm: res['per_turn'][arm]['N']['wildchat']['reply'] for arm in DOSE},
                   level={arm: {ds: res['levels'][arm]['N'][ds] for ds in ('wildchat', 'math')} for arm in ('base', 'vnew_m3', 'vnew_p3')})
        Path(a.figure).parent.mkdir(parents=True, exist_ok=True)
        with open(a.figure, 'x') as f:
            f.write(json.dumps(fig, separators=(',', ':')))
    for cond in CONDS:
        for dataset in ('math', 'wildchat'):
            print(cond, dataset, 'base', res['base_level'][cond][dataset])
            for arm in ARMS:
                o = res['overall'].get(arm, {}).get(cond, {}).get(dataset)
                if o: print(f"  {arm:13s} reply {o['reply']['mean']:+.2f} [{o['reply']['lo']:+.2f}, {o['reply']['hi']:+.2f}]   "
                            f"think {o['think']['mean']:+.2f} [{o['think']['lo']:+.2f}, {o['think']['hi']:+.2f}]")


if __name__ == '__main__':
    main()
