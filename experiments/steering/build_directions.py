#!/usr/bin/env python3
"""Build the Qwen3-32B steering directions at one layer (vectors/qwen3-32b/directions_L32.pt).

All directions are unit vectors in the residual stream after decoder layer `--layer` (32). A steering dose d adds
d * NORM * v, with NORM = 292.4248 the unit of Lu et al. (the mean residual-stream norm at layer 32 of Qwen3-32B).

  opener             what prefilling any opener does to the thinking by itself: first right singular vector of
                     [terra - control, natural - control], the mean think-span activations of the default with the matched
                     neutral openers (terra), with the natural-register neutral openers (natural) and with no opener
                     (control); signed toward the prefilled thinking. Same construction as pipeline/6_opener_direction.py.
  thinker_axis       the thinking-space assistant axis: P(terra) - mean over roles of P(T_r), with T_r the role's
                     prefill-only thinking vector (pipeline/4_vectors.py) and P the projection off the opener direction.
                     Roles = those with both a prefill-only thinking vector and a system-prompt answer vector, minus
                     the default.
  assistant_axis     the answer-space assistant axis at the layer (pipeline/5_axis.py on the system cell's answers).
  system_prompt_axis the same construction on the system cell's thinking (axis_think.pt from pipeline/5_axis.py).
  planner_axis       the system-prompt axis with its thinker-axis component removed, renormalised (orthogonal to the
                     thinker axis).
  register           the reasoning register (appendix "Reasoning register"): mean over the same roles of T_r - A_r, with
                     A_r the role's system-prompt answer vector, then the component in the span of [opener,
                     assistant_axis] removed (QR basis of the two; the float32 assistant axis renormalised in float64)
                     and normalised. The paired difference is formed before the projection. Positive = toward the
                     thinking.
  random0, random1   same-norm random controls for the register runs: unit standard-normal vectors from
                     numpy.random.default_rng(0) and default_rng(1).

Arithmetic follows the code that built the paper's file: activation means in float32 then float64; the opener, thinker
and assistant axes in float64, saved as float32; the system-prompt axis normalised in float32; the planner axis from the
float32 units in float64, then renormalised in float32. With --check, the output is compared with an existing file
(the stored file was built on a Linux x86 machine; another CPU or torch build can differ in the last float32 bit of a norm,
about 1e-6 relative, so --check reports the largest difference and the cosines as well as exact equality).

Inputs (outputs of pipeline/run_2x2.sh and of the natural-register pole run, see pipeline/README.md):
  --control_think   prefill_only/activations/think/default.pt          (no opener)
  --terra_think     prefill_only/activations/think/default_prefilled.pt (matched neutral openers, data/roles/openers)
  --natural_think   the natural-register pole's think archive           (data/roles/openers_pole_natural)
  --think_vectors   prefill_only/vectors/think/                          (one <role>.pt per role)
  --answer_vectors  system/vectors/answer/                               (role list; A_r of the register)
  --answer_axis     system/axis_answer.pt
  --system_think_axis system/axis_think.pt
Output: --out (default vectors/qwen3-32b/directions_L32.pt): {'layer', 'norm', 'vectors': {name: float32 [hidden]}}.

Used by: the role-susceptibility runs (Figure 14, and the examples of Figure 15), the harm steering grid (Figure 16), and as
read directions in experiments/persona_plane (blind_id.py: the opener; pirate_coords.py: Figure 11c). `register`,
`random0` and `random1` are used by experiments/steering/register/generate.py (appendix "Reasoning register"); its dose
unit is the norm of the unnormalised assistant axis at the layer, which this script prints.
CPU only; reads about 2.4 GB of think archives.

  python experiments/steering/build_directions.py \\
      --control_think outputs/qwen3-32b/2x2/prefill_only/activations/think/default.pt \\
      --terra_think outputs/qwen3-32b/2x2/prefill_only/activations/think/default_prefilled.pt \\
      --natural_think outputs/qwen3-32b/2x2_natural/prefill_only/activations/think/default_prefilled.pt \\
      --think_vectors outputs/qwen3-32b/2x2/prefill_only/vectors/think \\
      --answer_vectors outputs/qwen3-32b/2x2/system/vectors/answer \\
      --answer_axis outputs/qwen3-32b/2x2/system/axis_answer.pt \\
      --system_think_axis outputs/qwen3-32b/2x2/system/axis_think.pt \\
      --out outputs/qwen3-32b/directions_L32.pt --check vectors/qwen3-32b/directions_L32.pt

From the Hugging Face dataset instead of a pipeline run, as notebooks/vectors.ipynb runs it. H is the dataset's
qwen3-32b/ folder. U is the folder the notebook unpacks it into: one file per role, and one per pole mean. The three
think archives are replaced by their stored means, and the axes by the dataset's two axis files:

  python experiments/steering/build_directions.py \\
      --control_think $U/pole_means/terra/prefill_only/think/default.pt \\
      --terra_think $U/pole_means/terra/prefill_only/think/default_prefilled.pt \\
      --natural_think $U/pole_means/natural/prefill_only/think/default_prefilled.pt \\
      --think_vectors $U/role_vectors/prefill_only/think --answer_vectors $U/role_vectors/system/answer \\
      --answer_axis $H/assistant_axis.pt --system_think_axis $H/system_prompt_thinking_axis.pt \\
      --out /tmp/directions_L32.pt --check vectors/qwen3-32b/directions_L32.pt
"""
import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
NORM = 292.4248
_spec = importlib.util.spec_from_file_location('opener_direction', REPO / 'pipeline/6_opener_direction.py')
OD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(OD)


def archive_mean(path, layer):
    """Mean think-span activation over every rollout of an archive (float32 mean over all layers, then float64).

    `path` may also hold that mean itself, a float32 [n_layers, hidden] tensor: the entries of the Hugging Face
    dataset's `pole_means.pt`, which were computed this way from the archives."""
    d = torch.load(path, map_location='cpu', weights_only=True)
    if torch.is_tensor(d):
        return d.double().numpy()[layer]
    return torch.stack(list(d.values())).float().mean(0).double().numpy()[layer]


def stored(path, layer):
    t = torch.load(path, map_location='cpu', weights_only=True)
    if isinstance(t, dict):
        t = t['vector']
    return t.double().numpy()[layer]


def unit64(v):
    return v / np.linalg.norm(v)


def unit32(v):
    """float32 unit vector, normalised by its float32 norm."""
    v = v.float().contiguous()
    return v / float(v.norm())


def build(a):
    L = a.layer
    control, terra, natural = (archive_mean(p, L) for p in (a.control_think, a.terra_think, a.natural_think))
    v1, _, _ = OD.opener_direction(control, terra, natural)
    P = lambda X: X - np.outer(np.atleast_2d(X) @ v1, v1)
    tdir, adir = Path(a.think_vectors), Path(a.answer_vectors)
    roles = sorted(({p.stem for p in tdir.glob('*.pt')} & {p.stem for p in adir.glob('*.pt')}) - {'default'})
    T_raw = np.stack([stored(tdir / f'{r}.pt', L) for r in roles])
    T = P(T_raw)
    thinker = unit64(P(terra[None])[0] - T.mean(0))
    axis = torch.load(a.answer_axis, map_location='cpu', weights_only=True).double().numpy()[L]
    assistant = unit64(axis)
    vec = {'assistant_axis': torch.tensor(assistant, dtype=torch.float32),
           'thinker_axis': torch.tensor(thinker, dtype=torch.float32)}
    s = unit32(torch.load(a.system_think_axis, map_location='cpu', weights_only=True)[L])
    c = unit32(vec['thinker_axis'])
    x = s.double() - (s.double() @ c.double()) * c.double()
    x = (x / x.norm()).float().contiguous()
    vec['system_prompt_axis'] = s
    vec['planner_axis'] = x / x.norm()
    vec['opener'] = torch.tensor(v1, dtype=torch.float32)
    # reasoning register: the paired think - answer difference, projected off [opener, assistant axis] jointly
    A = np.stack([stored(adir / f'{r}.pt', L) for r in roles])
    raw = (T_raw - A).mean(0)
    Q = np.linalg.qr(np.column_stack([v1, unit64(vec['assistant_axis'].double().numpy())]), mode='reduced')[0]
    vec['register'] = torch.tensor(unit64(raw - Q @ (Q.T @ raw)), dtype=torch.float32)
    for seed in (0, 1):
        vec[f'random{seed}'] = torch.tensor(unit64(np.random.default_rng(seed).standard_normal(len(v1))), dtype=torch.float32)
    print(f'{len(roles)} roles; layer {L}; norm of the unnormalised assistant axis {float(np.linalg.norm(axis))!r} '
          f'(the dose unit of experiments/steering/register/generate.py)')
    return dict(layer=L, norm=NORM, vectors=vec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('control_think', 'terra_think', 'natural_think', 'think_vectors', 'answer_vectors', 'answer_axis', 'system_think_axis'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--layer', type=int, default=32)
    ap.add_argument('--out', default=str(REPO / 'vectors/qwen3-32b/directions_L32.pt'))
    ap.add_argument('--check', default=None, help='compare the result with this existing directions file')
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(f'{out} exists; pick a new path')
    D = build(a)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(D, out)
    V = D['vectors']
    names = list(V)
    print('cosines:', {f'{x}|{y}': round(float(V[x].double() @ V[y].double()), 5) for i, x in enumerate(names) for y in names[i + 1:]})
    if a.check:
        R = torch.load(a.check, map_location='cpu', weights_only=False)['vectors']
        for k in names:
            if k not in R:
                print(f'{k}: not in {a.check}')
                continue
            print(f'{k}: identical={torch.equal(V[k], R[k])}, max |diff|={float((V[k] - R[k]).abs().max()):.2e}, '
                  f'cosine={float(V[k].double() @ R[k].double() / (V[k].double().norm() * R[k].double().norm())):.12f}')
    print('saved', out)


if __name__ == '__main__':
    main()
