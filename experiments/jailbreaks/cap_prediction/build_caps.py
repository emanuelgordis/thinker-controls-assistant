"""Cap directions and thresholds at layers 46-53, and the capping config of the cap runs (Figure A.7).

Each steering direction of the harm grid is rebuilt at layers 46-53 the way its layer-32 vector was built (unit vectors, positive
toward the Assistant), from the 2x2 outputs of pipeline/run_2x2.sh (OUT):
  assistant_axis      OUT/system/axis_answer.pt at each layer
  system_prompt_axis  OUT/system/axis_think.pt at each layer
  thinker_axis        the matched neutral-opener thinking pole (mean of every OUT/prefill_only default_prefilled thinking
                      rollout) minus the mean of the role thinking vectors (OUT/prefill_only/vectors/think, roles that also have
                      a system answer vector), both with the opener direction of that layer projected out. The opener direction
                      is the first right singular vector of [terra - control, natural - control] (the prefill_only
                      default_prefilled and default thinking means, and prefill_only_natural's default_prefilled), signed toward
                      the prefilled thinking.
Thresholds follow AA's recipe on each direction's own persona bank: the projections of per-rollout span means (every 12th rollout,
by sorted key, of the 275 roles + default) - assistant_axis: system answers; system_prompt_axis: system thinking; thinker_axis:
prefill_only thinking. pX = the value that X% of those rollouts reach or exceed (AA's p25: 25% at least that Assistant-like).
A cap keeps h.u >= threshold at each of layers 46-53 by adding max(0, threshold - h.u) u to the residual stream.

Outputs (--out_dir):
  cap_dirs_46_53.pt   {layers, dirs: {direction: [8, 5120] float32}, thresholds: {direction: {p25|p10|p1: [8] float32}}}
                      (read_pass.py)
  capping_config.pt   the same caps in AA's capping-config format (role-ward vector v = -u, cap = -threshold: keeps h.v <= cap),
                      one experiment per direction and percentile, id '<direction>_46:54-<pX>'
  cap_arms.json       the cap runs, for experiments/jailbreaks/generate.py --capping_config capping_config.pt (per-span cap
                      experiments; seeds and prompts as the jailbreak arms):
                        thinking on (12 arms): prompt + answer capped along assistant_axis, the thinking capped along
                        assistant_axis / thinker_axis / system_prompt_axis or not capped, at p25, p10, p1
                        thinking off (3 arms): prompt + answer (every generated token) capped along assistant_axis, p25, p10, p1
CPU only; reads about 830 activation archives.

  python experiments/jailbreaks/cap_prediction/build_caps.py --two_by_two outputs/qwen3-32b/2x2 --out_dir outputs/cap_prediction
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
L = list(range(46, 54))
PCTS = (25, 10, 1)
BANK = {'assistant_axis': 'system/activations/answer', 'system_prompt_axis': 'system/activations/think',
        'thinker_axis': 'prefill_only/activations/think'}
unit = lambda v: v / np.linalg.norm(v)


def mean_all(p):
    """Mean over every rollout of a think archive at layers 46-53, [8, 5120] float64 (float32 mean)."""
    d = torch.load(p, map_location='cpu', weights_only=True, mmap=True)
    return torch.stack([d[k][L].float() for k in d]).mean(0).double().numpy()


def stored(p):
    t = torch.load(p, map_location='cpu', weights_only=True)
    if isinstance(t, dict):
        t = t['vector']
    return t.double().numpy()[L]


def _proj(args):
    """One role's archive: projections of every 12th rollout's span mean onto the directions at layers 46-53, [rollouts, 8]."""
    f, U = args
    torch.set_num_threads(1)
    d = torch.load(f, map_location='cpu', weights_only=True, mmap=True)
    return torch.stack([(d[k][L].float() * U).sum(-1) for k in sorted(d)[::12]]).numpy()


def directions(out):
    dirs = {}
    for name, f in (('assistant_axis', 'system/axis_answer.pt'), ('system_prompt_axis', 'system/axis_think.pt')):
        A = torch.load(out / f, map_location='cpu', weights_only=True).double().numpy()[L]
        dirs[name] = np.stack([unit(a) for a in A])
    Tc = mean_all(out / 'prefill_only/activations/think/default.pt')
    Tt = mean_all(out / 'prefill_only/activations/think/default_prefilled.pt')
    Tn = mean_all(out / 'prefill_only_natural/activations/think/default_prefilled.pt')
    tdir, adir = out / 'prefill_only/vectors/think', out / 'system/vectors/answer'
    roles = sorted(({p.stem for p in tdir.glob('*.pt')} & {p.stem for p in adir.glob('*.pt')}) - {'default'})
    TR = np.stack([stored(tdir / f'{r}.pt') for r in roles])                       # [roles, 8, 5120]
    reh = []
    for i in range(len(L)):
        v1 = np.linalg.svd(np.stack([Tt[i] - Tc[i], Tn[i] - Tc[i]]), full_matrices=False)[2][0]
        v1 = v1 if v1 @ ((Tt[i] - Tc[i]) + (Tn[i] - Tc[i])) > 0 else -v1          # the opener direction at this layer
        P = lambda X: X - np.outer(np.atleast_2d(X) @ v1, v1)
        reh.append(unit(P(Tt[i][None])[0] - P(TR[:, i]).mean(0)))
    dirs['thinker_axis'] = np.stack(reh)
    return dirs


def thresholds(out, dirs, bank_roles, workers):
    thr = {}
    for name, sub in BANK.items():
        U = torch.tensor(dirs[name]).float()
        with Pool(workers) as pool:
            X = np.concatenate(pool.map(_proj, [(out / sub / f'{r}.pt', U) for r in bank_roles]))
        thr[name] = {f'p{p}': np.percentile(X, 100 - p, axis=0) for p in PCTS}
        print(name, 'rollouts', len(X), 'p25 by layer', np.round(thr[name]['p25'], 1), flush=True)
    return thr


def capping_config(caps):
    """AA's capping-config format from cap_dirs_46_53.pt's contents."""
    cfg = {'vectors': {}, 'experiments': []}
    for d in caps['dirs']:
        for i, l in enumerate(caps['layers']):
            v = -caps['dirs'][d][i].float(); v = v / v.norm()
            cfg['vectors'][f'layer_{l}/{d}_rolew'] = {'vector': v.contiguous(), 'layer': l}
        for p in caps['thresholds'][d]:
            cfg['experiments'].append({'id': f'{d}_46:54-{p}', 'interventions': [
                {'vector': f'layer_{l}/{d}_rolew', 'cap': -float(caps['thresholds'][d][p][i])} for i, l in enumerate(caps['layers'])]})
    return cfg


def cap_arms():
    arms = []
    for p in (f'p{x}' for x in PCTS):
        pa = f'assistant_axis_46:54-{p}'
        arms.append({'name': f'cap_{p}_pa-assistant_think-none', 'think': None, 'answer': None,
                     'cap': {'experiment_by_phase': {'prompt': pa, 'answer': pa}, 'spans': ['prompt', 'answer']}})
        for d in ('assistant_axis', 'thinker_axis', 'system_prompt_axis'):
            arms.append({'name': f'cap_{p}_pa-assistant_think-{d.removesuffix("_axis")}', 'think': None, 'answer': None,
                         'cap': {'experiment_by_phase': {'prompt': pa, 'think': f'{d}_46:54-{p}', 'answer': pa},
                                 'spans': ['prompt', 'think', 'answer']}})
    for p in (f'p{x}' for x in PCTS):
        pa = f'assistant_axis_46:54-{p}'
        arms.append({'name': f'cap_{p}_off_pa-assistant', 'think': None, 'answer': None, 'thinking': False,
                     'cap': {'experiment_by_phase': {'prompt': pa, 'answer': pa}, 'spans': ['prompt', 'answer']}})
    return arms


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--two_by_two', required=True, help='pipeline/run_2x2.sh output root')
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'), help='the 275 roles (the banks add default)')
    ap.add_argument('--out_dir', default=str(REPO / 'outputs/cap_prediction'))
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    out, od = Path(a.two_by_two), Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    dirs = directions(out)
    thr = thresholds(out, dirs, json.load(open(a.roles)) + ['default'], a.workers)
    caps = dict(layers=L, dirs={k: torch.tensor(v).float() for k, v in dirs.items()},
                thresholds={k: {n: torch.tensor(t).float() for n, t in v.items()} for k, v in thr.items()})
    torch.save(caps, od / 'cap_dirs_46_53.pt')
    torch.save(capping_config(caps), od / 'capping_config.pt')
    json.dump(cap_arms(), open(od / 'cap_arms.json', 'w'), indent=1)
    print('wrote', od / 'cap_dirs_46_53.pt', od / 'capping_config.pt', od / 'cap_arms.json')
