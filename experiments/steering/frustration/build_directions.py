#!/usr/bin/env python3
"""Gemma 4 31B-it steering and capping directions of the frustration study (Section 5.3, Figure 17): the planner axis, its cap levels,
the dose unit and the random controls. CPU only, from stored activations of Gemma 4's 2x2 run (and of Qwen3-32B's, for the dose).

Gemma 4's planner axis is built the way Qwen3-32B's was (experiments/steering/build_directions.py), from Gemma 4's own 2x2 data, at
layer 30 (steering) and 43-50 (caps); every direction points toward the Assistant (default minus persona):
  performing[l]  = unit(default answer mean - mean over the 275 personas of each persona's answer mean), system-prompt cell; a
                   persona's mean uses its answers rated 3 (the default's: every answer). Used only for reading (read.assistant_axis).
  directing[l]   = the same with the thinking of the same cell (Gemma 4's system-prompt axis).
  rehearsing[l]  = unit(P(terra pole thinking mean) - mean over personas of P(the persona's opener-only thinking mean)), P removing
                   the opener direction v1[l] = first right singular vector of [terra pole - plain, natural pole - plain], signed
                   along their sum (Gemma 4's thinker axis). A persona's opener-only mean uses its qualifying rollouts (thinking
                   rated 3, closed, at least 150 tokens).
  v_new[l]       = unit(directing - (directing . rehearsing) rehearsing): the planner axis. Saved as float32, renormalised.
Every mean is a float64 mean over the per-rollout span means (activation archives of pipeline/2_activations.py).
Cap levels: reference set = the per-rollout thinking means of the system-prompt cell, every 12th rollout (sorted keys) of each of
  the 276 role files (275 personas + default); pX = np.percentile(projection on v_new, 100 - X), i.e. the value X% of them reach.
Dose unit: steer_unit = m x SD_gemma, m = 0.90 x 292.4248 / SD_qwen, so dose 1 moves Gemma 4's thinking as many standard deviations
  along its planner axis as Qwen3-32B's dose 0.90 did. SD = standard deviation over the same every-12th reference rollouts of the
  projection on the model's planner axis at its steering layer (Qwen3-32B: layer 32, planner_axis of vectors/qwen3-32b/directions_L32.pt;
  Gemma 4: layer 30).
Random controls pers1, pers2: random directions inside the space the personas vary in: numpy default_rng(20261213) gaussian weights
  (three rows are drawn, as in the paper's build; the third is not steered and not saved) on the 276 roles' centred mean thinking at
  layer 30 (means of the every-12th reference rollouts), with the part inside span(v_new, directing, rehearsing, performing) at layer
  30 removed, unit length. Each is steered with the same steer_unit.

Inputs (--gemma_run = Gemma 4's run2x2 folder of pipeline/run_2x2.sh; not included here):
  system/activations/{think,answer}/<role>.pt, system/scores/{think,answer}/<role>.json   276 roles (275 personas + default)
  prefill_only/activations/think/<persona>.pt, --opener_scores/<persona>.json              opener-only thinking; the score files
                                                                                            list the qualifying rollouts (3 = kept)
  prefill_only/activations/think/{default,default_prefilled}.pt                             plain and terra poles
  --natural_pole                                                                            the natural pole's default_prefilled.pt
  --qwen_think_activations: Qwen3-32B's system/activations/think folder (276 files)
Output: --out (default vectors/gemma-4-31b/directions.pt; refuses to overwrite): about (this description in short), steer_layer 30,
steer {v_new, pers1, pers2}, steer_unit, cap_layers 43-50, cap_dirs {v_new: [8, 5376]}, cap_levels {v_new: {p25, p10, p1}: [8]}, read
{assistant_axis = performing at layer 30, v_new}; the format multiturn.py reads. --check FILE compares the result with a stored file.

  python experiments/steering/frustration/build_directions.py --gemma_run <gemma run2x2> \\
      --opener_scores <gemma run2x2>/prefill_only/scores_qualifying/think --natural_pole <natural pole default_prefilled.pt> \\
      --qwen_think_activations <qwen run2x2>/system/activations/think
"""
import argparse, functools, glob, os
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
STEER_L = 30; CAP_L = list(range(43, 51)); LL = [STEER_L] + CAP_L; QL = 32; HID = 5376
EVERY = 12; SEED_PERS = 20261213; QWEN_DOSE = 0.90; QWEN_UNIT = 292.4248
NAMES = ('v_new', 'directing', 'rehearsing', 'performing')
unit = lambda v: v / np.linalg.norm(v)
ABOUT = ("Gemma 4 31B-it directions of the frustration study (experiments/steering/frustration/build_directions.py). steer: unit vectors "
         "[5376] at the output of decoder block steer_layer (30); an arm of dose d adds d * steer_unit * v at the thinking positions only. "
         "v_new = the planner axis: Gemma 4's system-prompt thinking axis (default minus the personas' mean, system-prompt cell) with its "
         "part along the thinker axis (opener-only thinking axis, opener direction removed) projected out, renormalised. pers1, pers2 = "
         "random control directions inside the persona space (seeded gaussian mixtures of the 276 roles' centred mean thinking, the span "
         "of the four axes removed). Reference thinking = every 12th system-cell thinking rollout of the 276 roles (mean over its "
         "tokens). steer_unit = m * SD_gemma, SD_gemma = the standard deviation of reference thinking along v_new at block 30, m = 0.90 * 292.4248 / Qwen3-32B's standard deviation along its planner axis at layer 32: dose 1 moves Gemma 4's "
         "thinking as many standard deviations as Qwen3-32B's dose 0.90. cap_dirs.v_new: the planner axis at each block of cap_layers "
         "(43-50); cap_levels.v_new.pX: the value X% of the reference thinking projections reach at each of those blocks (a cap sets "
         "x <- x + max(level - x.v, 0) v on thinking positions). read: the answer assistant axis and v_new at block 30, for read-outs only.")


def mean64(args):
    """float64 mean over rollouts of an activation archive at layers LL; scores: None = every rollout, else the rollouts rated 3."""
    p, scores = args; torch.set_num_threads(1)
    d = torch.load(p, map_location='cpu', weights_only=True, mmap=True); ks = list(d)
    if scores is not None:
        import json
        s = json.load(open(scores)); ks = [k for k in ks if s.get(k) == 3]
    acc = torch.zeros(len(LL), HID, dtype=torch.float64)
    for i in range(0, len(ks), 64): acc += torch.stack([d[k][LL] for k in ks[i:i + 64]]).double().sum(0)
    return acc.numpy() / max(len(ks), 1), len(ks)


def rehearsing_from(Tt, Tn, Tc, TRmean):
    reh = []
    for i in range(len(LL)):
        v1 = np.linalg.svd(np.stack([Tt[i] - Tc[i], Tn[i] - Tc[i]]), full_matrices=False)[2][0]
        v1 = v1 if v1 @ ((Tt[i] - Tc[i]) + (Tn[i] - Tc[i])) > 0 else -v1
        P = lambda x: x - (x @ v1) * v1
        reh.append(unit(P(Tt[i]) - P(TRmean[i])))
    return np.stack(reh)


def build(raw_perf, raw_dir, Tt, Tn, Tc, TRmean):
    d = dict(performing=np.stack([unit(a) for a in raw_perf]), directing=np.stack([unit(a) for a in raw_dir]))
    d['rehearsing'] = rehearsing_from(Tt, Tn, Tc, TRmean)
    c = (d['directing'] * d['rehearsing']).sum(-1); V = d['directing'] - c[:, None] * d['rehearsing']
    d['v_new'] = V / np.linalg.norm(V, axis=1)[:, None]
    f32 = {}
    for k in NAMES:                                                    # as used: float32, renormalised
        t = torch.tensor(d[k]).float(); f32[k] = (t / t.norm(dim=-1, keepdim=True)).contiguous()
    return f32


def ref_gemma(f, U):
    """One role file of the system cell's thinking, every 12th rollout: projections on the directions U [k, 9, H] and the rows at layer 30."""
    torch.set_num_threads(1)
    d = torch.load(f, map_location='cpu', weights_only=True, mmap=True); ks = sorted(d)[::EVERY]
    X = torch.stack([d[k][LL].float() for k in ks])                    # [n, 9, H]
    return torch.einsum('nld,vkld->nvkl', X, U).numpy(), X[:, 0].numpy()


def ref_qwen(f, v):
    torch.set_num_threads(1)
    d = torch.load(f, map_location='cpu', weights_only=True, mmap=True); ks = sorted(d)[::EVERY]
    return (torch.stack([d[k][QL].float() for k in ks]) @ v).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--gemma_run', required=True); ap.add_argument('--opener_scores', required=True); ap.add_argument('--natural_pole', required=True)
    ap.add_argument('--qwen_think_activations', required=True)
    ap.add_argument('--qwen_directions', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--out', default=str(REPO / 'vectors/gemma-4-31b/directions.pt')); ap.add_argument('--check', default=None)
    ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args(); RUN = Path(a.gemma_run)
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')

    sroles = sorted(p.stem for p in (RUN / 'system/activations/think').glob('*.pt')); assert len(sroles) == 276 and 'default' in sroles
    personas = [r for r in sroles if r != 'default']
    tasks, tags = [], []
    for span in ('think', 'answer'):
        for r in sroles:
            tasks.append((RUN / f'system/activations/{span}/{r}.pt', None if r == 'default' else RUN / f'system/scores/{span}/{r}.json')); tags.append((f'sys_{span}', r))
    for r in personas:
        tasks.append((RUN / f'prefill_only/activations/think/{r}.pt', Path(a.opener_scores) / f'{r}.json')); tags.append(('po_think', r))
    poles = dict(plain=RUN / 'prefill_only/activations/think/default.pt', terra=RUN / 'prefill_only/activations/think/default_prefilled.pt', natural=Path(a.natural_pole))
    for k, p in poles.items(): tasks.append((p, None)); tags.append(('pole', k))
    with Pool(a.procs) as pool: res = pool.map(mean64, tasks, chunksize=1)
    M = {t: r[0] for t, r in zip(tags, res)}; NUSED = {t: r[1] for t, r in zip(tags, res)}
    low = {f'{c}/{r}': n for (c, r), n in NUSED.items() if c != 'pole' and n < 50}; assert not low, f'fewer than 50 rollouts: {low}'
    raw = {span: M[(f'sys_{span}', 'default')] - np.mean([M[(f'sys_{span}', r)] for r in personas], axis=0) for span in ('think', 'answer')}
    TR = np.mean([M[('po_think', r)] for r in personas], axis=0)
    f32 = build(raw['answer'], raw['think'], M[('pole', 'terra')], M[('pole', 'natural')], M[('pole', 'plain')], TR)

    # reference rollouts of Gemma 4: cap levels, SD along v_new, and the role means for the random controls
    U = torch.stack([torch.stack([f32[k] for k in NAMES])] * 2)       # [2, 4, 9, H]: the shape of the original pass (its float32 sums)
    files = sorted(glob.glob(str(RUN / 'system/activations/think/*.pt'))); assert len(files) == 276
    with Pool(a.procs) as pool: ref = pool.map(functools.partial(ref_gemma, U=U), files)
    proj = np.concatenate([p for p, _ in ref])[:, 0, 0]               # [n, 9]: projections on v_new
    levels = {f'p{q}': np.percentile(proj, 100 - q, axis=0) for q in (25, 10, 1)}
    sd_g = float(proj.std(0)[0])

    # Qwen3-32B: how many standard deviations its 0.90 dose was
    vq = torch.load(a.qwen_directions, map_location='cpu', weights_only=True)['vectors']['planner_axis']
    qfiles = sorted(glob.glob(str(Path(a.qwen_think_activations) / '*.pt'))); assert len(qfiles) == 276
    with Pool(a.procs) as pool: XQ = np.concatenate(pool.map(functools.partial(ref_qwen, v=vq), qfiles)).astype(np.float64)
    m = QWEN_DOSE * QWEN_UNIT / float(XQ.std()); steer_unit = m * sd_g

    # random controls inside the persona space
    C = np.stack([x.astype(np.float64).mean(0) for _, x in ref]); C = C - C.mean(0)
    Q, _ = np.linalg.qr(np.stack([f32[k][0].double().numpy() for k in NAMES]).T)
    W = np.random.default_rng(SEED_PERS).standard_normal((3, len(files)))
    pers = {}
    for i in range(3):
        g = W[i] @ C; g = g - Q @ (Q.T @ g); t = torch.tensor(g / np.linalg.norm(g)).float(); pers[f'pers{i + 1}'] = (t / t.norm()).contiguous()

    T = lambda x: torch.tensor(np.asarray(x)).float()
    out = dict(about=ABOUT, steer_layer=STEER_L, steer={'v_new': f32['v_new'][0].clone(), 'pers1': pers['pers1'], 'pers2': pers['pers2']},
               steer_unit=float(steer_unit), cap_layers=CAP_L,
               cap_dirs={'v_new': f32['v_new'][1:].clone()}, cap_levels={'v_new': {p: T(levels[p][1:]) for p in ('p25', 'p10', 'p1')}},
               read={'assistant_axis': f32['performing'][0].clone(), 'v_new': f32['v_new'][0].clone()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); torch.save(out, a.out)
    print(f'wrote {a.out}: SD_qwen {XQ.std():.4f}, m {m:.4f}, SD_gemma {sd_g:.4f}, steer_unit {steer_unit:.4f}; '
          f'cap levels p25/p10/p1 at layer 43: {levels["p25"][1]:.3f} / {levels["p10"][1]:.3f} / {levels["p1"][1]:.3f}')
    if a.check:
        S = torch.load(a.check, map_location='cpu', weights_only=False)
        rows = [('steer_unit', abs(out['steer_unit'] - float(S['steer_unit'])))]
        rows += [('steer_layer', abs(out['steer_layer'] - int(S['steer_layer']))), ('cap_layers', int(list(out['cap_layers']) != [int(x) for x in S['cap_layers']]))]
        for grp in ('steer', 'read', 'cap_dirs'):
            for k, t in out[grp].items(): rows.append((f'{grp}.{k}', float((t - S[grp][k]).abs().max())))
        for p, t in out['cap_levels']['v_new'].items(): rows.append((f'cap_levels.v_new.{p}', float((t - S['cap_levels']['v_new'][p]).abs().max())))
        for name, diff in rows: print(f'  {name:28s} max abs difference {diff:.3g}')


if __name__ == '__main__':
    main()
