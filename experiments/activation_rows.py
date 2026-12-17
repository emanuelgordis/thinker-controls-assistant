"""Per-rollout span-mean activations at one layer, from either of two stores of the same values:

  full archive   <run>/<cell>/activations/<span>/<role>.pt (pipeline/2_activations.py): {rollout key: [n_layers, hidden]}
  layer file     <run>/activations_L<layer>/<cell>_<span>.pt (the Hugging Face dataset's activations_L32/, which
                 experiments/download_data.py puts there): {'layer': L, 'roles': {role: {'keys': [rollout keys in archive
                 order], 'x': [n, hidden], row i = archive[keys[i]][L]}}}

rows() returns {rollout key: [hidden] tensor} in archive order, in the archive's dtype (bf16), so a script computes the same
numbers from either store. The full archive is used when it exists.
"""
import os

_FILES = {}


def rows(run, cell, span, role, layer):
    """{rollout key: activation at `layer`} of one role's archive, or None if neither store has the role."""
    import torch
    full = os.path.join(run, cell, 'activations', span, f'{role}.pt')
    if os.path.exists(full):
        d = torch.load(full, map_location='cpu', mmap=True, weights_only=True)
        return {k: v[layer] for k, v in d.items()}
    part = os.path.join(run, f'activations_L{layer}', f'{cell}_{span}.pt')
    if not os.path.exists(part):
        return None
    if part not in _FILES:
        f = torch.load(part, map_location='cpu', mmap=True, weights_only=True)
        if f['layer'] != layer:
            raise ValueError(f'{part} holds layer {f["layer"]}, not {layer}')
        _FILES[part] = f['roles']
    e = _FILES[part].get(role)
    return None if e is None else dict(zip(e['keys'], e['x']))
